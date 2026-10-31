#!/usr/bin/env python3
"""Versioned, incremental BSN -> main core -> splitter collection (stdlib only)."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import sqlite3
import uuid
import zipfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

from legacy_mapper import (
    build_api1_tasks, build_api2_tasks, clean, field_value, http_call,
    json_list, looks_like_splitter, normalise_api2, path_get, pon_key, splitter_values,
    RateLimiter, read_csv_rows, request_key, response_fields, write_csv,
)
from splitter_parser import parse_splitters

SCHEMA = 1
CABLE_FIELDS = ['exchange1', 'exchange2', 'cable_code', 'core_start', 'core_end']
RELATION_FIELDS = ['olt_id', 'olt_slot', 'olt_port', 'exchange1', 'exchange2',
                   'cable_code', 'exchange', 'main_dp', 'core', 'bsn',
                   's6_splitter', 's6_port_id', 's2_splitter', 's2_port_id',
                   's3_splitter', 's3_port_id']
RELATION_META = ['onu_id', 'cable_key', 'api2_record_ordinal',
                 'api2_observation_id', 'api2_observed_at', 'relation_source',
                 'api1_discovery_bsn', 'api1_observation_id', 'api1_observed_at',
                 'response_onu_id']


def now():
    return datetime.now(timezone.utc).isoformat(timespec='seconds')


def dump(path, obj):
    path = Path(path)
    temp = path.with_name(path.name + '.tmp')
    temp.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding='utf-8')
    temp.replace(path)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def load_config(path):
    from legacy_mapper import expand_env
    cfg = expand_env(json.loads(Path(path).read_text(encoding='utf-8-sig')))
    for stage in ('api1', 'api2'):
        if not cfg[stage].get('response', {}).get('success_path'):
            raise ValueError(stage + ': explicit business success_path is required')
    if cfg['api1']['response'].get('records_path') != 'bsn_cia.bsn.0.path':
        raise ValueError('API1 must select bsn_cia.bsn.0.path for the supplied API schema')
    return cfg


def namespace(cfg, name):
    # Endpoint/parser changes invalidate cache; secrets are never persisted here.
    return request_key({'namespace': name, 'schema': SCHEMA, 'apis': {
        s: {k: v for k, v in cfg[s].items() if k in ('url', 'method', 'payload_template', 'response')}
        for s in ('api1', 'api2')
    }})


def parse_response(stage, response, cfg, subject):
    rcfg = cfg.get('response', {})
    if clean(path_get(response, rcfg['success_path'])) not in {
        clean(v) for v in rcfg.get('success_values', ['000000'])
    }:
        raise ValueError('API business status is not successful')
    if stage == 'api1':
        bsn_record = path_get(response, 'bsn_cia.bsn.0')
        if bsn_record.get('bsn') and clean(bsn_record['bsn']) != subject:
            raise ValueError('API1 returned a different BSN')
        records = path_get(response, rcfg['records_path'])
        if not isinstance(records, list):
            raise ValueError('API1 path must be a list')
        fields = response_fields(cfg, stage)
        result = []
        for record in records:
            if not isinstance(record, dict):
                raise ValueError('API1 path record must be an object')
            if re.sub(r'[^a-z]', '', clean(record.get('type')).lower()) != 'maincore':
                continue
            row = {k: field_value(record, fields[k]) for k in CABLE_FIELDS}
            # The API returns exchange2=null for some valid main cores.  Its
            # cable endpoint accepts exchange2="" and returns real results.
            exchange2_aliases = {re.sub(r'[^a-z0-9]', '', alias.lower())
                                 for alias in fields['exchange2']}
            exchange2_present = any(re.sub(r'[^a-z0-9]', '', key.lower()) in exchange2_aliases
                                    for key in record)
            if not exchange2_present:
                raise ValueError('Missing exchange2 field in main core record')
            if not all(row[k] for k in CABLE_FIELDS if k != 'exchange2'):
                raise ValueError('Incomplete main core; never borrow fields from other records')
            start, end = int(row['core_start']), int(row['core_end'])
            if start < 0 or end < start:
                raise ValueError('Invalid main core interval')
            row.update(core_start=str(start), core_end=str(end), bsn=subject)
            row['cable_key'] = request_key({k: row[k] for k in CABLE_FIELDS})
            if row not in result:
                result.append(row)
        return result
    valid, _ = split_api2_rows(response, cfg, subject)
    return valid


def api2_explicit_no_mapping(response):
    """Recognize the observed cable API's exact business no-record response."""
    if not isinstance(response, dict):
        return False
    body = response.get('maincable_cia')
    if not isinstance(body, dict):
        return False
    exception = body.get('exception')
    return (isinstance(exception, dict)
            and clean(exception.get('errorno')) == 'MAINCABLE_CIA_005'
            and clean(exception.get('errmsg')).casefold() == 'no record found')


def api2_raw_columns(record):
    return {
        'exchange1': field_value(record, ['exchange1']),
        'exchange2': field_value(record, ['exchange2']),
        'cable_code': field_value(record, ['cablecode', 'cableCode', 'cable_code']),
        'exchange': field_value(record, ['exchange']),
        'main_dp': field_value(record, ['maindp', 'mainDp', 'main_dp']),
        'core': field_value(record, ['core']),
        's6_splitter': field_value(record, ['s6splitterid', 's6SplitterId']),
        's6_port_id': field_value(record, ['s6portid', 's6PortId']),
        's2_splitter': field_value(record, ['s2splitterid', 's2SplitterId', 's2Id']),
        's2_port_id': field_value(record, ['s2portid', 's2PortId']),
        's3_splitter': field_value(record, ['s3splitterid', 's3SplitterId', 's3Id']),
        's3_port_id': field_value(record, ['s3portid', 's3PortId']),
    }


def split_api2_rows(response, cfg, subject):
    """Retain valid cable relations and separately flag malformed IDs."""
    rcfg = cfg.get('response', {})
    records = path_get(response, rcfg['records_path'])
    if not isinstance(records, list):
        raise ValueError('API2 result must be a list (schema error, not an empty topology)')
    valid, invalid = [], []
    for ordinal, record in enumerate(records, 1):
        if not isinstance(record, dict):
            raise ValueError('API2 result row must be an object')
        # Parse each row in isolation to prevent inheritance from a different BSN.
        local_cfg = {'response': {'fields': rcfg.get('fields', {})}}
        raw = api2_raw_columns(record)
        for row in normalise_api2(record, local_cfg, subject):
            row = {**row, **raw}
            row['response_record_ordinal'] = str(ordinal)
            if row['splitter_stage'] == 'S2' and not row['s2_splitter']:
                row['s2_splitter'] = row['splitter_core_id']
                row['s2_port_id'] = row['splitter_port_id']
            if row['splitter_stage'] == 'S3' and not row['s3_splitter']:
                row['s3_splitter'] = row['splitter_core_id']
                row['s3_port_id'] = row['splitter_port_id']
            if looks_like_splitter(row['splitter_id']):
                if row not in valid:
                    valid.append(row)
            else:
                invalid.append({**row, 'reason': 'invalid_splitter_identifier'})
    return valid, invalid


class Store:
    def __init__(self, path, ns):
        self.path, self.ns = Path(path), ns
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as db:
            db.execute('''CREATE TABLE IF NOT EXISTS observations (
                id INTEGER PRIMARY KEY, namespace TEXT, stage TEXT, request_key TEXT,
                subject TEXT, payload_json TEXT, status TEXT, response_json TEXT,
                error TEXT, observed_at TEXT, provenance TEXT, import_id TEXT UNIQUE)''')
            db.execute('CREATE INDEX IF NOT EXISTS lookup ON observations(namespace,stage,request_key,id)')
            columns = ','.join(f'{name} TEXT NOT NULL DEFAULT \"\"' for name in
                               RELATION_FIELDS + RELATION_META)
            db.execute('CREATE TABLE IF NOT EXISTS bsn_splitter_current ('
                       'namespace TEXT NOT NULL,' + columns + ','
                       'PRIMARY KEY(namespace,bsn,cable_key,api2_record_ordinal))')
            existing = {row[1] for row in db.execute('PRAGMA table_info(bsn_splitter_current)')}
            for name in RELATION_FIELDS + RELATION_META:
                if name not in existing:
                    db.execute(f'ALTER TABLE bsn_splitter_current ADD COLUMN {name} TEXT NOT NULL DEFAULT ""')
            db.execute('CREATE INDEX IF NOT EXISTS bsn_splitter_lookup '
                       'ON bsn_splitter_current(namespace,bsn)')
            db.execute('CREATE INDEX IF NOT EXISTS bsn_splitter_bsn_only '
                       'ON bsn_splitter_current(bsn)')
            db.execute('CREATE TABLE IF NOT EXISTS uim_bsn_bindings ('
                       'namespace TEXT NOT NULL,bsn TEXT NOT NULL,pon_key TEXT NOT NULL,'
                       'onu_id TEXT NOT NULL,ont TEXT NOT NULL,updated_at TEXT NOT NULL,'
                       'PRIMARY KEY(namespace,bsn))')

    def connect(self):
        db = sqlite3.connect(self.path, timeout=60)
        db.row_factory = sqlite3.Row
        return db

    def latest(self, stage, key):
        with self.connect() as db:
            row = db.execute('SELECT * FROM observations WHERE namespace=? AND stage=? AND request_key=? ORDER BY id DESC LIMIT 1',
                             (self.ns, stage, key)).fetchone()
        return dict(row) if row else None

    def fresh(self, stage, key, ttl_days, empty_ttl_days, current=None):
        row = self.latest(stage, key)
        if not row or row['status'] not in ('success', 'no_mapping'):
            return None
        current = current or datetime.now(timezone.utc)
        observed = datetime.fromisoformat(row['observed_at'])
        if observed.tzinfo is None:
            return None
        age = (current - observed).total_seconds()
        ttl = empty_ttl_days if row['status'] == 'no_mapping' else ttl_days
        return row if 0 <= age < ttl * 86400 else None

    def put(self, stage, task, status, response, error='', observed_at=None,
            provenance='live_api', import_id=None):
        key, subject, payload = task
        with self.connect() as db:
            db.execute('''INSERT OR IGNORE INTO observations
                (namespace,stage,request_key,subject,payload_json,status,response_json,
                 error,observed_at,provenance,import_id) VALUES(?,?,?,?,?,?,?,?,?,?,?)''',
                (self.ns, stage, key, subject, json.dumps(payload), status,
                 json.dumps(response), error, observed_at or now(), provenance, import_id))
        return self.latest(stage, key)

    def relations_for_bsn(self, bsn):
        with self.connect() as db:
            rows = db.execute('SELECT * FROM bsn_splitter_current '
                              'WHERE namespace=? AND bsn=? ORDER BY cable_key,api2_record_ordinal',
                              (self.ns, bsn)).fetchall()
        return [dict(row) for row in rows]

    def register_candidates(self, candidates):
        """Persist exact UIM BSN identities, including across separate PON batches."""
        with self.connect() as db:
            db.executemany('INSERT INTO uim_bsn_bindings '
                           '(namespace,bsn,pon_key,onu_id,ont,updated_at) VALUES (?,?,?,?,?,?) '
                           'ON CONFLICT(namespace,bsn) DO UPDATE SET '
                           'pon_key=excluded.pon_key,onu_id=excluded.onu_id,'
                           'ont=excluded.ont,updated_at=excluded.updated_at',
                           [(self.ns, r['bsn'], r['pon_key'], r['onu_id'], r['ont'], now())
                            for r in candidates])
            for r in candidates:
                olt = r['pon_key'].split('|')
                if len(olt) != 3:
                    raise ValueError('Invalid PON key: ' + r['pon_key'])
                db.execute('UPDATE bsn_splitter_current SET '
                           'olt_id=?,olt_slot=?,olt_port=?,onu_id=? '
                           'WHERE namespace=? AND bsn=? AND '
                           '(response_onu_id="" OR response_onu_id=?)',
                           (*olt, r['onu_id'], self.ns, r['bsn'], r['onu_id']))
                db.execute('UPDATE bsn_splitter_current SET '
                           'olt_id="",olt_slot="",olt_port="",onu_id="" '
                           'WHERE namespace=? AND bsn=? AND '
                           'response_onu_id!="" AND response_onu_id!=?',
                           (self.ns, r['bsn'], r['onu_id']))

    def materialize_api2_response(self, cable_key, response, cfg, observation, cable=None):
        """Store every explicit API2 BSN, even if its UIM PON is in another batch."""
        records = path_get(response, cfg['response']['records_path'])
        if not isinstance(records, list):
            raise ValueError('API2 result must be a list')
        cable = cable or {}
        payload_cable = response.get('maincable_cia', {})
        bsns = {field_value(record, ['bsn', 'serviceNo']) for record in records
                if isinstance(record, dict)} - {''}
        bindings = {}
        if bsns:
            marks = ','.join('?' for _ in bsns)
            with self.connect() as db:
                rows = db.execute('SELECT * FROM uim_bsn_bindings WHERE namespace=? '
                                  f'AND bsn IN ({marks})', [self.ns] + sorted(bsns)).fetchall()
                bindings = {row['bsn']: dict(row) for row in rows}
        materialized = []
        for ordinal, record in enumerate(records, 1):
            if not isinstance(record, dict):
                raise ValueError('API2 result row must be an object')
            bsn = field_value(record, ['bsn', 'serviceNo'])
            if not bsn:
                continue
            raw = api2_raw_columns(record)
            raw['exchange1'] = raw['exchange1'] or cable.get('exchange1') or clean(payload_cable.get('exchange1'))
            raw['exchange2'] = raw['exchange2'] or cable.get('exchange2') or clean(payload_cable.get('exchange2'))
            raw['cable_code'] = raw['cable_code'] or cable.get('cable_code') or clean(payload_cable.get('cableCode'))
            if not raw['core']:
                start = cable.get('core_start') or clean(payload_cable.get('coreStart'))
                end = cable.get('core_end') or clean(payload_cable.get('coreEnd'))
                raw['core'] = start if start == end else ''
            response_onu = field_value(record, ['niden', 'onuId', 'ontId'])
            binding = bindings.get(bsn)
            matched = binding and (not response_onu or response_onu == binding['onu_id'])
            olt = binding['pon_key'].split('|') if matched else ['', '', '']
            materialized.append({**raw, 'olt_id': olt[0], 'olt_slot': olt[1],
                                 'olt_port': olt[2], 'bsn': bsn,
                                 'onu_id': binding['onu_id'] if matched else '',
                                 'response_onu_id': response_onu,
                                 'cable_key': cable_key,
                                 'api2_record_ordinal': str(ordinal),
                                 'api2_observation_id': str(observation['id']),
                                 'api2_observed_at': observation['observed_at'],
                                 'relation_source': 'api2_explicit_bsn',
                                 'api1_discovery_bsn': cable.get('bsn', ''),
                                 'api1_observation_id': str(cable.get('api1_observation_id', '')),
                                 'api1_observed_at': cable.get('api1_observed_at', '')})
        names = RELATION_FIELDS + RELATION_META
        placeholders = ','.join('?' for _ in range(len(names) + 1))
        with self.connect() as db:
            db.execute('DELETE FROM bsn_splitter_current WHERE namespace=? AND cable_key=?',
                       (self.ns, cable_key))
            db.executemany('INSERT INTO bsn_splitter_current (namespace,' + ','.join(names) +
                           ') VALUES (' + placeholders + ')',
                           [(self.ns,) + tuple(row.get(name, '') for name in names)
                            for row in materialized])
        return len(materialized)

    def clear_cable_relations(self, cable_key):
        """An explicit empty cable result supersedes older materialized rows."""
        with self.connect() as db:
            db.execute('DELETE FROM bsn_splitter_current WHERE namespace=? AND cable_key=?',
                       (self.ns, cable_key))

    def reclassify_api2_no_record(self):
        """Repair saved no-record errors, even when their BSN is not queried again."""
        with self.connect() as db:
            rows = db.execute('''SELECT old.* FROM observations AS old
                WHERE old.namespace=? AND old.stage='api2' AND old.status='failed'
                  AND old.id=(SELECT MAX(new.id) FROM observations AS new
                              WHERE new.namespace=old.namespace AND new.stage=old.stage
                                AND new.request_key=old.request_key)''', (self.ns,)).fetchall()
        repaired = 0
        for item in rows:
            row = dict(item)
            try:
                raw = json.loads(row['response_json'])
                if not api2_explicit_no_mapping(raw):
                    continue
                task = (row['request_key'], row['subject'], json.loads(row['payload_json']))
                self.put('api2', task, 'no_mapping', raw,
                         observed_at=row['observed_at'],
                         provenance='revalidated_cached_response')
                self.clear_cable_relations(row['subject'])
                repaired += 1
            except (TypeError, ValueError, json.JSONDecodeError):
                continue
        return repaired

    def fresh_relations(self, candidate, ttl_days):
        rows = self.relations_for_bsn(candidate['bsn'])
        return self._validated_fresh(candidate, rows, ttl_days)

    @staticmethod
    def _validated_fresh(candidate, rows, ttl_days):
        if not rows:
            return []
        olt_id, olt_slot, olt_port = candidate['pon_key'].split('|')
        expected = (olt_id, olt_slot, olt_port, candidate['onu_id'])
        current = datetime.now(timezone.utc)
        for row in rows:
            if tuple(row[k] for k in ('olt_id', 'olt_slot', 'olt_port', 'onu_id')) != expected:
                return []
            try:
                observed = datetime.fromisoformat(row['api2_observed_at'])
                if observed.tzinfo is None or not 0 <= (current - observed).total_seconds() < ttl_days * 86400:
                    return []
            except (TypeError, ValueError):
                return []
        return rows if any(looks_like_splitter(value) and
                           re.search(rf'{stage.upper()}(?:SS|LL)?$', value)
                           for row in rows for stage in ('s2', 's3')
                           for value in splitter_values(row[stage + '_splitter'])) else []

    def fresh_relation_map(self, candidates, ttl_days):
        by_bsn = {r['bsn']: r for r in candidates}
        grouped = defaultdict(list)
        bsns = list(by_bsn)
        with self.connect() as db:
            for offset in range(0, len(bsns), 500):
                batch = bsns[offset:offset + 500]
                marks = ','.join('?' for _ in batch)
                rows = db.execute('SELECT * FROM bsn_splitter_current WHERE namespace=? '
                                  f'AND bsn IN ({marks})', [self.ns] + batch).fetchall()
                for row in rows:
                    grouped[row['bsn']].append(dict(row))
        return {bsn: valid for bsn, candidate in by_bsn.items()
                if (valid := self._validated_fresh(candidate, grouped[bsn], ttl_days))}

    def replace_relations(self, candidates, relations, cables, complete):
        """Materialize accepted API relations; partial runs retain unrelated rows."""
        cable_lookup = {row['cable_key']: row for row in cables}
        grouped = {}
        for relation in relations:
            bsn, cable_key = relation['bsn'], relation['cable_key']
            ordinal = str(relation.get('response_record_ordinal') or '1')
            key = bsn, cable_key, ordinal
            cable = cable_lookup.get(cable_key, {})
            candidate_pon = relation['pon_key'].split('|')
            if len(candidate_pon) != 3:
                raise ValueError('Invalid PON key for relation: ' + relation['pon_key'])
            record = grouped.setdefault(key, {
                'olt_id': candidate_pon[0], 'olt_slot': candidate_pon[1],
                'olt_port': candidate_pon[2],
                'exchange1': relation.get('exchange1') or cable.get('exchange1', ''),
                'exchange2': relation.get('exchange2') or cable.get('exchange2', ''),
                'cable_code': relation.get('cable_code') or cable.get('cable_code', ''),
                'exchange': relation.get('exchange', ''), 'main_dp': relation.get('main_dp', ''),
                'core': relation.get('core') or (cable.get('core_start', '')
                        if cable.get('core_start') == cable.get('core_end') else ''),
                'bsn': bsn, 's6_splitter': relation.get('s6_splitter', ''),
                's6_port_id': relation.get('s6_port_id', ''),
                's2_splitter': relation.get('s2_splitter', ''),
                's2_port_id': relation.get('s2_port_id', ''),
                's3_splitter': relation.get('s3_splitter', ''),
                's3_port_id': relation.get('s3_port_id', ''),
                'onu_id': relation['onu_id'], 'cable_key': cable_key,
                'api2_record_ordinal': ordinal,
                'api2_observation_id': str(relation.get('api2_observation_id', '')),
                'api2_observed_at': relation.get('api2_observed_at', ''),
                'relation_source': relation.get('relation_source', ''),
                'api1_discovery_bsn': relation.get('api1_discovery_bsn', ''),
                'api1_observation_id': str(relation.get('api1_observation_id', '')),
                'api1_observed_at': relation.get('api1_observed_at', ''),
                'response_onu_id': relation.get('response_onu_id', ''),
            })
            if relation['splitter_stage'] in ('S2', 'S3'):
                stage = relation['splitter_stage'].lower()
                if not record[stage + '_splitter']:
                    record[stage + '_splitter'] = relation['splitter_id']
                    record[stage + '_port_id'] = relation.get('splitter_port_id', '')
        bsns = ({key[0] for key in grouped} if not complete else
                {r['bsn'] for r in candidates})
        names = RELATION_FIELDS + RELATION_META
        placeholders = ','.join('?' for _ in range(len(names) + 1))
        with self.connect() as db:
            db.executemany('DELETE FROM bsn_splitter_current WHERE namespace=? AND bsn=?',
                           [(self.ns, bsn) for bsn in bsns])
            db.executemany('INSERT INTO bsn_splitter_current (namespace,' + ','.join(names) +
                           ') VALUES (' + placeholders + ')',
                           [(self.ns,) + tuple(row.get(name, '') for name in names)
                            for row in grouped.values()])
        return len(grouped)


class RunLock:
    """OS advisory lock, released even after process termination; Windows/Linux."""
    def __init__(self, path):
        self.path = Path(path)

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.handle = self.path.open('a+b')
        self.handle.seek(0, 2)
        if self.handle.tell() == 0:
            self.handle.write(b'0'); self.handle.flush()
        self.handle.seek(0)
        try:
            if os.name == 'nt':
                import msvcrt
                msvcrt.locking(self.handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(self.handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            self.handle.close()
            raise RuntimeError('Another collector is using this store; wait for it to finish')
        return self

    def __exit__(self, *_):
        self.handle.close()


def collect_stage(stage, tasks, cfg, store, args, limiter):
    selected, pending = {}, []
    reparsed = 0
    for task in tasks:
        row = store.fresh(stage, task[0], args.ttl_days, args.empty_ttl_days)
        if row is None:
            prior = store.latest(stage, task[0])
            if prior and prior['status'] == 'failed' and prior['response_json'] not in ('null', '', None):
                try:
                    raw = json.loads(prior['response_json'])
                    repaired_status = ('no_mapping' if stage == 'api2' and api2_explicit_no_mapping(raw)
                                       else 'success' if parse_response(stage, raw, cfg, task[1])
                                       else 'no_mapping')
                    repaired = store.put(stage, task, repaired_status, raw,
                                         observed_at=prior['observed_at'],
                                         provenance='revalidated_cached_response')
                    row = store.fresh(stage, task[0], args.ttl_days, args.empty_ttl_days)
                    if row and row['id'] == repaired['id']:
                        reparsed += 1
                except Exception:
                    pass
        if row:
            selected[task[0]] = row
        else:
            pending.append(task)
    reused = len(selected)
    if args.limit is not None:
        pending = pending[:args.limit]
    print(f'[{stage}] total={len(tasks)} reused={reused} reparsed={reparsed} requests={len(pending)}', flush=True)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(http_call, cfg, task[2], args.retries, limiter): task for task in pending}
        for count, future in enumerate(as_completed(futures), 1):
            task = futures[future]
            response = None
            try:
                result = future.result()
                response = json.loads(result.get('response_json') or 'null')
                if result['status'] != 'success':
                    if stage == 'api2' and api2_explicit_no_mapping(response):
                        status, error = 'no_mapping', ''
                    else:
                        raise ValueError(result.get('error', 'API call failed'))
                else:
                    parsed = parse_response(stage, response, cfg, task[1])
                    status, error = ('success' if parsed else 'no_mapping'), ''
            except Exception as exc:
                status, error = 'failed', str(exc)
            selected[task[0]] = store.put(stage, task, status, response, error)
            if count % 25 == 0 or count == len(pending):
                print(f'[{stage}] committed={count}/{len(pending)}', flush=True)
    audit = {'total': len(tasks), 'reused': reused, 'reparsed': reparsed, 'requested': len(pending),
             'unresolved_requests': sum(k not in selected or selected[k]['status'] == 'failed' for k, _, _ in tasks),
             'no_mapping': sum(r['status'] == 'no_mapping' for r in selected.values())}
    return selected, audit


def prepare(args):
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    if (output / 'preparation.json').exists():
        raise ValueError('Use a new preparation directory; existing scope must remain reproducible')
    months = set(args.months.split(','))
    events = [r for r in read_csv_rows(Path(args.events)) if r['detected_time'][:7] in months]
    if not events:
        raise ValueError('No OM events in requested months')
    targets, ledger, wanted = [], [], set()
    for event in events:
        parsed, unresolved = parse_splitters(event['event_description'])
        pons = json_list(event.get('confirmed_pons_json', '[]'))
        wanted.update(pons)  # Includes PON-level OM without explicit S2/S3 names.
        ledger.append({**event, 'splitter_count': len(parsed),
                       'parse_status': 'unresolved_shorthand' if unresolved else 'parsed' if parsed else 'no_splitter_identifier',
                       'unresolved_fragments_json': json.dumps(unresolved)})
        for label in parsed:
            for pon in pons or ['']:
                targets.append({**{k: event[k] for k in ('event_id', 'reference_no', 'detected_time')},
                                **label, 'stage': label['splitter_stage'], 'pon_key': pon,
                                'target_status': 'ready' if pon else 'no_confirmed_pon'})
    scope = set(wanted)
    if args.scope_pons:
        scope = {r['pon_key'] for r in read_csv_rows(Path(args.scope_pons))}
    scope_mode = 'scope-pons' if args.scope_pons else args.scope
    by_identity = {}
    invalid = []
    for row in read_csv_rows(Path(args.uim)):
        pon = pon_key(row.get('OLT_ID'), row.get('OLT_SLOT'), row.get('OLT_PORT'))
        if scope_mode != 'all' and pon not in scope:
            continue
        bsn, niden = clean(row.get('SERVICENO')), clean(row.get('NIDEN'))
        if not bsn or not pon or not re.fullmatch(r'\d{12}', niden):
            invalid.append({'bsn': bsn, 'pon_key': pon, 'niden': niden, 'reason': 'missing_bsn_pon_or_exact_12_digit_niden'})
            continue
        key = bsn, pon, niden
        by_identity[key] = {'bsn': bsn, 'serviceno': bsn, 'pon_key': pon, 'onu_id': niden,
                            'ont': str(int(niden[-3:])), 'uim_card_name': clean(row.get('CARD_NAME'))}
    candidates = list(by_identity.values())
    counts = Counter(r['bsn'] for r in candidates)
    addresses = Counter((r['pon_key'], r['ont']) for r in candidates)
    conflicts = [dict(r, reason='conflicting_bsn_or_pon_ont') for r in candidates
                 if counts[r['bsn']] > 1 or addresses[r['pon_key'], r['ont']] > 1]
    candidates = [r for r in candidates if counts[r['bsn']] == 1 and addresses[r['pon_key'], r['ont']] == 1]
    write_csv(output / 'candidate_onus.csv', candidates, ['bsn', 'serviceno', 'pon_key', 'onu_id', 'ont', 'uim_card_name'])
    write_csv(output / 'stage_targets.csv', targets)
    write_csv(output / 'om_event_ledger.csv', ledger)
    write_csv(output / 'uim_review.csv', invalid + conflicts, ['bsn', 'pon_key', 'niden', 'onu_id', 'reason'])
    write_csv(output / 'scope_pons.csv', [{'pon_key': p} for p in sorted({r['pon_key'] for r in candidates})], ['pon_key'])
    per_month = []
    for month in sorted(months):
        e = [r for r in ledger if r['detected_time'].startswith(month)]
        per_month.append({'month': month, 'all_om_events': len(e),
                          'events_with_splitter': sum(r['splitter_count'] > 0 for r in e),
                          'events_with_confirmed_pon': sum(bool(json_list(r.get('confirmed_pons_json', '[]'))) for r in e),
                          'splitter_pon_target_rows': sum(r['detected_time'].startswith(month) for r in targets)})
    write_csv(output / 'monthly_label_coverage.csv', per_month)
    summary = {'months': sorted(months), 'created_at': now(), 'candidate_onus': len(candidates),
               'candidate_pons': len({r['pon_key'] for r in candidates}),
               'invalid_or_conflicting_uim_rows': len(invalid) + len(conflicts),
               'uim_sha256': digest(args.uim), 'event_master_sha256': digest(args.events),
               'scope': scope_mode, 'monthly_coverage': per_month,
               'historical_topology_note': 'Query time is observation time, not January-April effective time.'}
    dump(output / 'preparation.json', summary)
    print(json.dumps(summary, indent=2))


def import_legacy(args, cfg, store):
    # Imported responses are revalidated and retain the ORIGINAL collection time.
    db = sqlite3.connect(Path(args.legacy_cache).resolve().as_uri() + '?mode=ro', uri=True)
    db.row_factory = sqlite3.Row
    accepted, rejected = 0, 0
    with db:
        rows = db.execute("SELECT * FROM api_cache WHERE status='success'").fetchall()
    db.close()
    for row in rows:
        stage = row['stage']
        if stage not in ('api1', 'api2'):
            continue
        payload = json.loads(row['payload_json'])
        key = request_key(payload)
        existing = store.latest(stage, key)
        if existing and existing['observed_at'] >= row['updated_at']:
            continue
        try:
            response = json.loads(row['response_json'])
            parsed = parse_response(stage, response, cfg[stage], row['subject'])
            observed = datetime.fromisoformat(row['updated_at'])
            if observed.tzinfo is None:
                raise ValueError('Legacy timestamp lacks timezone')
        except Exception:
            rejected += 1
            continue
        import_id = request_key({'ns': store.ns, 'stage': stage, 'key': key,
                                 'time': row['updated_at'], 'response': response})
        store.put(stage, (key, row['subject'], payload), 'success' if parsed else 'no_mapping',
                  response, observed_at=row['updated_at'], provenance='legacy_endpoint_unverified', import_id=import_id)
        accepted += 1
    print(json.dumps({'imported': accepted, 'rejected': rejected,
                      'note': 'Legacy store had no endpoint identity; operator must supply matching config.'}))


def build_relations(candidates, cables, topology, allow_reverse_bsn=False):
    by_bsn = {r['bsn']: r for r in candidates}
    by_onu = defaultdict(list)
    for r in candidates:
        by_onu[r['onu_id']].append(r)
    cable_owners = defaultdict(set)
    cable_map = {}
    discovered_cables = {}
    own_cables = defaultdict(set)
    for c in cables:
        cable_owners[c['cable_key']].add(c['bsn'])
        cable_map[c['bsn'], c['cable_key']] = c
        discovered_cables.setdefault(c['cable_key'], c)
        own_cables[c['bsn']].add(c['cable_key'])
    relations, ambiguous = [], []
    for topo in topology:
        bsn, onu = topo.get('response_bsn', ''), topo.get('response_onu_id', '')
        candidate = by_bsn.get(bsn) if bsn else None
        if not bsn and onu and len(by_onu[onu]) == 1:
            candidate = by_onu[onu][0]
        owned = candidate is not None and candidate['bsn'] in cable_owners[topo['cable_key']]
        reverse_verified = (allow_reverse_bsn and bsn and candidate is not None
                            and topo['cable_key'] in discovered_cables
                            and not own_cables.get(candidate['bsn']))
        if not (owned or reverse_verified):
            reason = ('api2_bsn_cable_conflicts_with_own_api1'
                      if allow_reverse_bsn and bsn and candidate is not None
                      and own_cables.get(candidate['bsn']) else
                      'no_exact_current_bsn_or_onu_cable_chain')
            ambiguous.append({**topo, 'reason': reason})
            continue
        if onu and onu != candidate['onu_id']:
            ambiguous.append({**topo, 'reason': 'response_onu_disagrees_with_exact_uim'})
            continue
        cable = cable_map[candidate['bsn'], topo['cable_key']] if owned else discovered_cables[topo['cable_key']]
        relations.append({**candidate, **topo,
                          'relation_source': 'cable_api_chain' if owned else 'cable_api_reverse_bsn',
                          'api1_discovery_bsn': cable['bsn'],
                          'api1_observed_at': cable['api1_observed_at'],
                          'api1_observation_id': cable['api1_observation_id'],
                          'api1_provenance': cable['api1_provenance']})
    return relations, ambiguous


def stored_stage_relations(candidate, records):
    """Rehydrate accepted BSN rows for a new snapshot without another API call."""
    result = []
    for record in records:
        for stage in ('S2', 'S3'):
            lower = stage.lower()
            for splitter in splitter_values(record[lower + '_splitter']):
                if not looks_like_splitter(splitter) or not re.search(rf'{stage}(?:SS|LL)?$', splitter):
                    continue
                result.append({**candidate, **record,
                               'pon_key': candidate['pon_key'],
                               'response_bsn': candidate['bsn'],
                               'splitter_id': splitter,
                               'splitter_core_id': re.sub(r'(?:SS|LL)$', '', splitter),
                               'splitter_stage': stage,
                               'splitter_port_id': record[lower + '_port_id'],
                               'response_record_ordinal': record['api2_record_ordinal'],
                               'relation_source': 'stored_bsn_relation'})
    return result


def review_targets(targets, ledger, candidates, memberships):
    """Keep every OM, with explicit unresolved PON/splitter review reasons."""
    pons = {r['pon_key'] for r in candidates}
    other_pons = defaultdict(set)
    for pon, stage, splitter in memberships:
        other_pons[stage, splitter].add(pon)
    audited, matches = [], []
    per_event = defaultdict(list)
    for target in targets:
        per_event[target['event_id']].append(target)
    coverage = []
    for event in ledger:
        rows = per_event[event['event_id']]
        confirmed = set(json_list(event.get('confirmed_pons_json', '[]')))
        labels = {(r['stage'], r['splitter_core_id']) for r in rows}
        matched_labels, matched_pons = set(), set()
        for r in rows:
            if memberships.get((r['pon_key'], r['stage'], r['splitter_core_id'])):
                matched_labels.add((r['stage'], r['splitter_core_id']))
                matched_pons.add(r['pon_key'])
        missing_labels, missing_pons = labels - matched_labels, confirmed - matched_pons
        issues = set()
        if not confirmed:
            issues.add('no_confirmed_pon')
        if not rows:
            issues.add('no_parsed_splitter_identifier')
        if missing_labels and confirmed:
            issues.add('splitter_not_matched_on_confirmed_pons')
        if missing_pons and labels:
            issues.add('confirmed_pon_without_matched_splitter')
        if event.get('parse_status') == 'unresolved_shorthand':
            issues.add('unresolved_splitter_shorthand')
        for target in rows:
            pon, stage, splitter = target['pon_key'], target['stage'], target['splitter_core_id']
            bsns = memberships.get((pon, stage, splitter), [])
            label = (stage, splitter)
            alternatives = sorted(other_pons.get(label, set()) - {pon})
            if bsns:
                reason = 'matched'
            elif not pon:
                reason = 'no_confirmed_pon'
            elif pon not in pons:
                reason = 'pon_not_in_uim_candidates'
            elif label in missing_labels:
                reason = ('splitter_found_outside_confirmed_pons' if alternatives
                          else 'splitter_not_mapped_to_confirmed_pons')
            elif pon in missing_pons:
                reason = 'confirmed_pon_without_matched_splitter'
            else:
                reason = 'cross_product_non_pair'
            audited.append({**target, 'topology_usable': bool(bsns), 'matched_onus': len(bsns),
                            'review_reason': reason, 'other_candidate_pons_json': json.dumps(alternatives)})
            matches.extend({**target, 'bsn': bsn} for bsn in bsns)
        coverage.append({**event, 'target_rows': len(rows),
                         'matched_target_rows': sum(bool(memberships.get((r['pon_key'], r['stage'], r['splitter_core_id'])))
                                                    for r in rows),
                         'parsed_splitter_ids': len(labels), 'matched_splitter_ids': len(matched_labels),
                         'confirmed_pon_count': len(confirmed), 'matched_confirmed_pons': len(matched_pons),
                         'unmatched_splitter_ids_json': json.dumps(sorted(f'{stage}:{splitter}' for stage, splitter in missing_labels)),
                         'unmatched_confirmed_pons_json': json.dumps(sorted(missing_pons)),
                         'requires_review': bool(issues), 'review_reasons': '|'.join(sorted(issues))})
    return audited, matches, coverage


def topology_changes(previous, current):
    old = {r['bsn']: r for r in previous}
    result = []
    keys = ['pon_key', 'onu_id', 's2_splitter_ids_json', 's3_splitter_ids_json',
            's2_port_ids_json', 's3_port_ids_json']
    for r in current:
        before = old.get(r['bsn'])
        if not before:
            change = 'first_observation'
        elif r['topology_status'] != 'mapped':
            change = 'currently_unresolved' if before['topology_status'] == 'mapped' else ''
        elif before['topology_status'] != 'mapped':
            change = 'resolved'
        else:
            change = 'observed_relation_changed' if any(before[k] != r[k] for k in keys) else ''
        if change:
            result.append({'bsn': r['bsn'], 'change_type': change,
                           'before_json': json.dumps({k: before.get(k) for k in keys}) if before else '',
                           'after_json': json.dumps({k: r[k] for k in keys})})
    return result


def discover_from_api2_bsns(candidates, cfg, store, args, limiter, initial_covered=None):
    """Seed each PON, then query only BSNs not named by discovered cable responses.

    The API2 BSN is joined to exact UIM identity; an anonymous response never
    covers other customers on the cable. This can fall back to every BSN when
    cable responses are incomplete, so coverage is measured rather than assumed.
    """
    by_bsn = {r['bsn']: r for r in candidates}
    by_pon = defaultdict(list)
    for row in candidates:
        by_pon[row['pon_key']].append(row)
    for rows in by_pon.values():
        rows.sort(key=lambda r: r['bsn'])
    attempted, covered = set(), set(initial_covered or ())
    tasks1, tasks2, cables, topology, invalid_api2 = [], [], [], [], []
    selected1, selected2 = {}, {}
    seen_cables, seen_api2_tasks = set(), set()
    stage_audits = {'api1': [], 'api2': []}
    rounds = 0
    while True:
        seeds = []
        for pon in sorted(by_pon):
            seed = next((r for r in by_pon[pon]
                         if r['bsn'] not in attempted and r['bsn'] not in covered), None)
            if seed is not None:
                seeds.append(seed)
        if not seeds:
            break
        rounds += 1
        new_tasks1 = build_api1_tasks(seeds, cfg['api1'])
        chosen1, audit1 = collect_stage('api1', new_tasks1, cfg['api1'], store, args, limiter)
        stage_audits['api1'].append(audit1)
        tasks1.extend(new_tasks1)
        selected1.update(chosen1)
        attempted.update(r['bsn'] for r in seeds)
        new_cables = []
        for key, bsn, _ in new_tasks1:
            row = chosen1.get(key)
            if row and row['status'] == 'success':
                for cable in parse_response('api1', json.loads(row['response_json']), cfg['api1'], bsn):
                    pair = bsn, cable['cable_key']
                    if pair in seen_cables:
                        continue
                    seen_cables.add(pair)
                    new_cables.append({**cable, 'api1_observed_at': row['observed_at'],
                                       'api1_observation_id': row['id'],
                                       'api1_provenance': row['provenance']})
        cables.extend(new_cables)
        new_tasks2 = []
        for task in build_api2_tasks(new_cables, cfg['api2']):
            if task[0] not in seen_api2_tasks:
                seen_api2_tasks.add(task[0])
                new_tasks2.append(task)
        if new_tasks2:
            chosen2, audit2 = collect_stage('api2', new_tasks2, cfg['api2'], store, args, limiter)
            stage_audits['api2'].append(audit2)
            tasks2.extend(new_tasks2)
            selected2.update(chosen2)
            cable_lookup = {c['cable_key']: c for c in new_cables}
            for key, cable_key, _ in new_tasks2:
                row = chosen2.get(key)
                if not row:
                    continue
                if row['status'] == 'no_mapping':
                    store.clear_cable_relations(cable_key)
                    continue
                if row['status'] != 'success':
                    continue
                response = json.loads(row['response_json'])
                store.materialize_api2_response(cable_key, response, cfg['api2'], row,
                                                cable_lookup.get(cable_key))
                valid, invalid = split_api2_rows(response, cfg['api2'], cable_key)
                invalid_api2.extend({**item, 'api2_observed_at': row['observed_at'],
                                     'api2_observation_id': row['id'],
                                     'api2_provenance': row['provenance']} for item in invalid)
                for item in valid:
                    topology.append({**item, 'api2_observed_at': row['observed_at'],
                                     'api2_observation_id': row['id'],
                                     'api2_provenance': row['provenance']})
                    bsn = item.get('response_bsn', '')
                    candidate = by_bsn.get(bsn)
                    if (candidate and item['splitter_stage'] in ('S2', 'S3')
                            and (not item.get('response_onu_id')
                                 or item['response_onu_id'] == candidate['onu_id'])):
                        covered.add(bsn)
        print(f'[reverse] round={rounds} api1_seeds={len(attempted)} '
              f'api2_covered={len(covered)} remaining={len(set(by_bsn) - covered - attempted)}',
              flush=True)
        if args.reverse_rounds and rounds >= args.reverse_rounds:
            break
    def combined(stage, tasks, selected):
        audits = stage_audits[stage]
        return {'total': len(tasks),
                'reused': sum(a['reused'] for a in audits),
                'reparsed': sum(a['reparsed'] for a in audits),
                'requested': sum(a['requested'] for a in audits),
                'unresolved_requests': sum(key not in selected or selected[key]['status'] == 'failed'
                                           for key, _, _ in tasks),
                'no_mapping': sum(selected[key]['status'] == 'no_mapping'
                                  for key, _, _ in tasks if key in selected)}
    discovery = {'rounds': rounds, 'seed_bsns': len(attempted),
                 'api2_covered_bsns': len(covered),
                 'unprocessed_bsns': len(set(by_bsn) - covered - attempted)}
    return (tasks1, selected1, cables, tasks2, selected2, topology,
            invalid_api2, combined('api1', tasks1, selected1),
            combined('api2', tasks2, selected2), discovery)


def run(args, cfg, store):
    work, root = Path(args.work_dir), Path(args.store_dir)
    repaired = store.reclassify_api2_no_record()
    if repaired:
        print(f'[api2] reclassified_saved_no_record={repaired}', flush=True)
    candidates = list(read_csv_rows(work / 'candidate_onus.csv'))
    if not candidates:
        raise ValueError('Empty candidate scope')
    if len({r['bsn'] for r in candidates}) != len(candidates):
        raise ValueError('Duplicate BSN in candidate scope')
    targets = list(read_csv_rows(work / 'stage_targets.csv'))
    # Online production wrapper shares one limiter across stable PON batches.
    # This prevents each resumed batch from restarting with a fresh rate burst.
    limiter = getattr(args, 'shared_limiter', None) or RateLimiter(args.rps)
    reverse = getattr(args, 'reverse_expand', False)
    store.register_candidates(candidates)
    persisted = store.fresh_relation_map(candidates, args.ttl_days) if reverse else {}
    discovery = {}
    if reverse:
        initial_covered = set(persisted)
        by_pon = defaultdict(list)
        for candidate in candidates:
            by_pon[candidate['pon_key']].append(candidate['bsn'])
        for bsns in by_pon.values():
            # Cross-batch API2 rows may cover an entire PON. Query one seed
            # unless this PON already has an accepted, materialized relation.
            if (all(bsn in persisted for bsn in bsns) and
                    all(all(row['relation_source'] == 'api2_explicit_bsn'
                            for row in persisted[bsn]) for bsn in bsns)):
                initial_covered.discard(min(bsns))
        (tasks1, selected1, cables, tasks2, selected2, topology, invalid_api2,
         audit1, audit2, discovery) = discover_from_api2_bsns(
             candidates, cfg, store, args, limiter, initial_covered=initial_covered)
    else:
        tasks1 = build_api1_tasks(candidates, cfg['api1'])
        selected1, audit1 = collect_stage('api1', tasks1, cfg['api1'], store, args, limiter)
        cables = []
        for key, bsn, _ in tasks1:
            row = selected1.get(key)
            if row and row['status'] == 'success':
                for cable in parse_response('api1', json.loads(row['response_json']), cfg['api1'], bsn):
                    cables.append({**cable, 'api1_observed_at': row['observed_at'],
                                   'api1_observation_id': row['id'], 'api1_provenance': row['provenance']})
        tasks2 = build_api2_tasks(cables, cfg['api2'])
        selected2, audit2 = collect_stage('api2', tasks2, cfg['api2'], store, args, limiter)
        topology, invalid_api2 = [], []
        cable_lookup = {c['cable_key']: c for c in cables}
        for key, cable_key, _ in tasks2:
            row = selected2.get(key)
            if row and row['status'] == 'no_mapping':
                store.clear_cable_relations(cable_key)
            elif row and row['status'] == 'success':
                response = json.loads(row['response_json'])
                store.materialize_api2_response(cable_key, response, cfg['api2'], row,
                                                cable_lookup.get(cable_key))
                valid_rows, invalid_rows = split_api2_rows(response, cfg['api2'], cable_key)
                for invalid in invalid_rows:
                    invalid_api2.append({**invalid, 'api2_observed_at': row['observed_at'],
                                         'api2_observation_id': row['id'], 'api2_provenance': row['provenance']})
                for topo in valid_rows:
                    topology.append({**topo, 'api2_observed_at': row['observed_at'],
                                     'api2_observation_id': row['id'], 'api2_provenance': row['provenance']})
    relations, ambiguous = build_relations(candidates, cables, topology, allow_reverse_bsn=reverse)
    live_bsns = {r['bsn'] for r in relations}
    queried_bsns = {task[1] for task in tasks1}
    for candidate in candidates:
        if (candidate['bsn'] in persisted and candidate['bsn'] not in live_bsns
                and candidate['bsn'] not in queried_bsns):
            relations.extend(stored_stage_relations(candidate, persisted[candidate['bsn']]))
    sid = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ') + '_' + uuid.uuid4().hex[:8]
    folder = root / 'snapshots' / sid
    folder.mkdir(parents=True)
    relation_fields = list(dict.fromkeys(['bsn', 'serviceno', 'pon_key', 'onu_id', 'ont', 'uim_card_name',
        'splitter_id', 'splitter_core_id', 'splitter_stage', 'splitter_port_id', 'cable_key',
        'relation_source', 'api1_observed_at', 'api2_observed_at', 'api1_observation_id', 'api2_observation_id',
        'api1_provenance', 'api2_provenance'] + [k for r in relations for k in r]))
    write_csv(folder / 'onu_splitter_relations.csv', relations, relation_fields)
    write_csv(folder / 'ambiguous_api2_relations.csv', ambiguous,
              list(dict.fromkeys(['reason'] + [k for r in ambiguous for k in r])))
    write_csv(folder / 'invalid_api2_identifiers_review.csv', invalid_api2,
              list(dict.fromkeys(['reason', 'cable_key', 'response_record_ordinal', 'splitter_id',
                                  'response_bsn', 'api2_observed_at'] + [k for r in invalid_api2 for k in r])))
    by_bsn = defaultdict(list)
    for r in relations:
        by_bsn[r['bsn']].append(r)
    wide = []
    memberships = defaultdict(list)
    for c in candidates:
        record = {**c, 'snapshot_id': sid, 'snapshot_created_at': now()}
        for stage in ('S2', 'S3'):
            rr = [r for r in by_bsn[c['bsn']] if r['splitter_stage'] == stage]
            ids = sorted({r['splitter_core_id'] for r in rr})
            record[stage.lower() + '_splitter_ids_json'] = json.dumps(ids)
            record[stage.lower() + '_port_ids_json'] = json.dumps(sorted({r['splitter_port_id'] for r in rr if r['splitter_port_id']}))
            record[stage.lower() + '_evidence'] = 'cable_api' if ids else ''
            for splitter in ids:
                memberships[c['pon_key'], stage, splitter].append(c['bsn'])
        record['topology_status'] = 'mapped' if by_bsn[c['bsn']] else 'unresolved_or_no_mapping'
        wide.append(record)
    write_csv(folder / 'onu_topology_exact_api_primary.csv', wide)
    ledger = list(read_csv_rows(work / 'om_event_ledger.csv'))
    target_audit, matches, event_coverage = review_targets(targets, ledger, candidates, memberships)
    fields = list(targets[0]) if targets else ['event_id', 'detected_time', 'stage', 'pon_key', 'splitter_core_id']
    target_fields = fields + ['topology_usable', 'matched_onus', 'review_reason', 'other_candidate_pons_json']
    write_csv(folder / 'stage_targets.csv', target_audit, target_fields)
    write_csv(folder / 'unmatched_splitter_targets_review.csv',
              [r for r in target_audit if r['review_reason'] not in ('matched', 'cross_product_non_pair')], target_fields)
    event_fields = list(ledger[0]) if ledger else ['event_id', 'detected_time']
    event_fields += ['target_rows', 'matched_target_rows', 'parsed_splitter_ids', 'matched_splitter_ids',
                     'confirmed_pon_count', 'matched_confirmed_pons', 'unmatched_splitter_ids_json',
                     'unmatched_confirmed_pons_json', 'requires_review', 'review_reasons']
    write_csv(folder / 'om_event_coverage.csv', event_coverage, event_fields)
    write_csv(folder / 'om_events_for_review.csv', [r for r in event_coverage if r['requires_review']], event_fields)
    write_csv(folder / 'unmapped_onus_review.csv', [r for r in wide if r['topology_status'] != 'mapped'], list(wide[0]))
    write_csv(folder / 'om_onu_matches.csv', matches, fields + ['bsn'])
    import shutil
    for name in ('om_event_ledger.csv', 'monthly_label_coverage.csv', 'preparation.json', 'uim_review.csv'):
        shutil.copy2(work / name, folder / name)
    selected_audit = []
    for stage, tasks, chosen in [('api1', tasks1, selected1), ('api2', tasks2, selected2)]:
        for key, subject, _ in tasks:
            r = chosen.get(key, {})
            selected_audit.append({'stage': stage, 'request_key': key, 'subject': subject,
                                   **{k: r.get(k, '') for k in ('id', 'status', 'observed_at', 'provenance', 'error')}})
    write_csv(folder / 'request_audit.csv', selected_audit)
    complete = (audit1['unresolved_requests'] == audit2['unresolved_requests'] == 0
                and discovery.get('unprocessed_bsns', 0) == 0)
    materialized_rows = store.replace_relations(candidates, relations, cables, complete)
    summary = {'status': 'complete' if complete else 'partial', 'snapshot_id': sid,
               'discovery_mode': 'reverse_expand' if reverse else 'per_bsn',
               'discovery': discovery,
               'materialized_bsn_relation_rows': materialized_rows,
               'namespace': store.ns, 'created_at': now(), 'api1': audit1, 'api2': audit2,
               'candidate_onus': len(candidates), 'mapped_onus': sum(r['topology_status'] == 'mapped' for r in wide),
               'all_om_events': len(ledger), 'om_events_requiring_review': sum(r['requires_review'] for r in event_coverage),
               'stage_target_rows': len(targets), 'usable_target_rows': sum(r['topology_usable'] for r in target_audit),
               'ambiguous_relation_rows': len(ambiguous), 'ttl_days': args.ttl_days,
               'invalid_api2_identifier_rows': len(invalid_api2),
               'empty_ttl_days': args.empty_ttl_days,
               'candidate_scope_sha256': digest(work / 'candidate_onus.csv'),
               'historical_validity': 'current_observed_topology_used_as_historical_proxy',
               'historical_proxy_policy': 'User accepted current queried topology as substitute for unavailable historical topology; retain observation times and unmatched cases.',
               'note': 'complete means requests processed; inspect unresolved topology and target coverage'}
    pointer = root / ('latest_' + store.ns[:12] + '_' + summary['candidate_scope_sha256'][:12] + '.json')
    previous, previous_id = [], ''
    if pointer.exists():
        previous_id = json.loads(pointer.read_text(encoding='utf-8'))['snapshot_id']
        previous = list(read_csv_rows(root / 'snapshots' / previous_id / 'onu_topology_exact_api_primary.csv'))
    changes = topology_changes(previous, wide)
    write_csv(folder / 'topology_changes.csv', changes, ['bsn', 'change_type', 'before_json', 'after_json'])
    summary['previous_complete_snapshot_id'] = previous_id
    summary['change_rows'] = len(changes)
    summary['file_sha256'] = {p.name: digest(p) for p in folder.iterdir() if p.is_file()}
    dump(folder / 'snapshot_manifest.json', summary)
    # Separate pointers for each scope AND endpoint namespace; partial snapshots never replace latest.
    if complete:
        dump(pointer, {'snapshot_id': sid, 'manifest': str((folder / 'snapshot_manifest.json').resolve())})
    reviews = root / 'reviews'
    reviews.mkdir(exist_ok=True)
    review = reviews / ('topology_review_' + sid + '.zip')
    with zipfile.ZipFile(review.with_suffix('.tmp'), 'w', zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(folder.iterdir()):
            if path.is_file():
                archive.write(path, arcname=sid + '/' + path.name)
    review.with_suffix('.tmp').replace(review)
    print(json.dumps(summary, indent=2))
    print('Snapshot: ' + str(folder.resolve()), flush=True)
    print('Review ZIP: ' + str(review.resolve()), flush=True)
    return 0 if complete else 2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    prep = sub.add_parser('prepare')
    prep.add_argument('--events', required=True)
    prep.add_argument('--uim', required=True)
    prep.add_argument('--months', default='2026-01,2026-02,2026-03,2026-04')
    prep.add_argument('--scope', choices=['om-pons', 'all'], default='om-pons')
    prep.add_argument('--scope-pons', help='Optional fixed production scope CSV with pon_key')
    prep.add_argument('--output', required=True)
    lookup = sub.add_parser('lookup', help='Read the materialized BSN-to-splitter table without calling APIs')
    lookup.add_argument('--config', required=True)
    lookup.add_argument('--store-dir', required=True)
    lookup.add_argument('--namespace', default='pon-production')
    lookup.add_argument('--bsn', required=True)
    for name in ('run', 'import-legacy'):
        cmd = sub.add_parser(name)
        cmd.add_argument('--config', required=True)
        cmd.add_argument('--store-dir', required=True)
        cmd.add_argument('--namespace', default='pon-production')
        if name == 'import-legacy':
            cmd.add_argument('--legacy-cache', required=True)
        else:
            cmd.add_argument('--work-dir', required=True)
            cmd.add_argument('--workers', type=int, default=2)
            cmd.add_argument('--rps', type=float, default=1)
            cmd.add_argument('--retries', type=int, default=3)
            cmd.add_argument('--ttl-days', type=float, default=7)
            cmd.add_argument('--empty-ttl-days', type=float, default=1)
            cmd.add_argument('--limit', type=int)
            cmd.add_argument('--reverse-expand', action='store_true',
                             help='Seed each PON and join API2 BSNs back to exact UIM; query uncovered BSNs iteratively')
            cmd.add_argument('--reverse-rounds', type=int,
                             help='Pilot only: stop reverse expansion after this many rounds; snapshot remains partial')
    args = parser.parse_args()
    if args.command == 'prepare':
        prepare(args)
        return
    cfg = load_config(args.config)
    root = Path(args.store_dir)
    root.mkdir(parents=True, exist_ok=True)
    if args.command == 'lookup':
        store = Store(root / 'topology_history.sqlite3', namespace(cfg, args.namespace))
        rows = store.relations_for_bsn(args.bsn)
        print(json.dumps({'bsn': args.bsn, 'row_count': len(rows), 'relations': rows},
                         ensure_ascii=False, indent=2))
        return
    with RunLock(root / 'collector.lock'):
        store = Store(root / 'topology_history.sqlite3', namespace(cfg, args.namespace))
        if args.command == 'import-legacy':
            import_legacy(args, cfg, store)
        else:
            if args.workers < 1 or args.rps <= 0 or args.ttl_days < 0 or args.empty_ttl_days < 0 or args.retries < 0:
                raise ValueError('Invalid workers/rps/TTL/retries')
            if args.limit is not None and args.limit < 1:
                raise ValueError('limit must be positive')
            if args.reverse_rounds is not None and args.reverse_rounds < 1:
                raise ValueError('reverse-rounds must be positive')
            if args.reverse_expand and args.limit is not None:
                raise ValueError('Use --reverse-rounds for reverse pilot; --limit would obscure uncovered BSNs')
            if args.reverse_rounds and not args.reverse_expand:
                raise ValueError('--reverse-rounds requires --reverse-expand')
            raise SystemExit(run(args, cfg, store))


if __name__ == '__main__':
    main()

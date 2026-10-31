import re

TOKEN = re.compile(
    r'(?<![A-Z0-9])'
    r'(?:(?P<prefix>[A-Z0-9]+(?:RP|XS))\s*)?'
    r'(?P<number>\d{1,3})\s*'
    r'(?P<stage>S[23])'
    r'(?P<suffix>SS|LL)?'
    r'(?![A-Z0-9])',
    re.IGNORECASE,
)


def clean_text(value):
    return re.sub(r'\s+', ' ', str(value).replace('\xa0', ' ')).strip()


def parse_splitters(description):
    """Return expanded S2/S3 identifiers in their order of appearance.

    A shorthand item inherits the most recent explicit prefix.  Numeric parts
    are padded to three digits, so ``KSG884RP001S2, 02S2`` yields
    ``KSG884RP001S2`` and ``KSG884RP002S2``.
    """
    normalized = clean_text(description).upper()
    current_prefix = None
    rows = []
    unresolved = []
    for match in TOKEN.finditer(normalized):
        explicit_prefix = match.group('prefix')
        if explicit_prefix:
            current_prefix = explicit_prefix.upper()
        number_reported = match.group('number')
        number = number_reported.zfill(3)
        stage = match.group('stage').upper()
        suffix = (match.group('suffix') or '').upper()
        if current_prefix is None:
            unresolved.append(match.group(0))
            continue
        splitter_core = current_prefix + number + stage
        rows.append({
            'splitter_id': splitter_core + suffix,
            'splitter_core_id': splitter_core,
            'splitter_prefix': current_prefix,
            'splitter_number': number,
            'splitter_stage': stage,
            'variant_suffix': suffix,
            'source_fragment': match.group(0).replace(' ', ''),
            'prefix_source': 'explicit' if explicit_prefix else 'inherited',
            'expanded_from_shorthand': not bool(explicit_prefix),
            'parse_confidence': 'high' if explicit_prefix else 'medium',
        })
    # Remove exact repeats within one description while preserving order.
    unique = []
    seen = set()
    for row in rows:
        key = row['splitter_id']
        if key not in seen:
            seen.add(key)
            unique.append(row)
    return unique, unresolved



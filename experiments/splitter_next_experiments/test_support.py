import gzip
import json
import tempfile
import unittest
import zipfile
from pathlib import Path

import pandas as pd

from support import SourceFiles, booleans, freeze_output, protect_output


class SourceTests(unittest.TestCase):
    def test_directory_and_zip_remote_pointer_and_gzip_have_identical_inputs(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary)/"source"
            directory=root/"scores/month/abc"
            directory.mkdir(parents=True)
            (directory/"score_audit.json").write_text('{"complete":true}')
            (root/"refit_202608_latest.json").write_text(json.dumps(dict(directory="/remote/server/run/scores/month/abc")))
            with gzip.open(directory/"sample.csv.gz","wt") as stream:
                stream.write("event_id,object_id,flag\n0001,0009,False\n")
            archive=Path(temporary)/"review.zip"
            with zipfile.ZipFile(archive,"w") as stream:
                for path in root.rglob("*"):
                    if path.is_file():stream.write(path,str(path.relative_to(root)))
            for source in (root,archive):
                with SourceFiles(source) as files:
                    self.assertEqual(files.resolve_replay(),"scores/month/abc")
                    frame=files.read_csv("scores/month/abc/sample.csv.gz")
                    self.assertEqual(frame.event_id.iloc[0],"0001")
                    self.assertEqual(frame.object_id.iloc[0],"0009")
                    self.assertFalse(booleans(frame.flag).iloc[0])

    def test_changed_inputs_and_output_inside_source_are_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary)
            freeze_output(root,dict(a=1))
            freeze_output(root,dict(a=1))
            with self.assertRaisesRegex(ValueError,"changed"):
                freeze_output(root,dict(a=2))
            with self.assertRaisesRegex(ValueError,"outside"):
                protect_output(root,root/"new")

    def test_unknown_boolean_not_silently_true(self):
        self.assertEqual(booleans(pd.Series(["False","true","0",1])).tolist(),[False,True,False,True])
        with self.assertRaises(ValueError):booleans(pd.Series(["unknown"]))


if __name__ == "__main__":unittest.main()

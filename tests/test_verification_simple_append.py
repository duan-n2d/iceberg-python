# Licensed to the Apache Software Foundation (ASF) under one
# or more contributor license agreements.  See the NOTICE file
# distributed with this work for additional information
# regarding copyright ownership.  The ASF licenses this file
# to you under the Apache License, Version 2.0 (the
# "License"); you may not use this file except in compliance
# with the License.  You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing,
# software distributed under the License is distributed on an
# "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
# KIND, either express or implied.  See the License for the
# specific language governing permissions and limitations
# under the License.
import json
import os
from collections import Counter
from datetime import datetime
from pathlib import Path, PurePosixPath
from urllib.parse import urlparse

import pyarrow as pa
import pytest

from pyiceberg.io.pyarrow import PyArrowFile, PyArrowFileIO
from pyiceberg.table import StaticTable

pytestmark = pytest.mark.skipif("ICEBERG_VERIFICATION_DIR" not in os.environ, reason="ICEBERG_VERIFICATION_DIR is not set")

FIXTURE = PurePosixPath("reference-tables/v2/simple-append-parquet-data")


class _ReferenceTableFileIO(PyArrowFileIO):
    """Resolve generator-local manifest and data paths inside the fixture checkout."""

    def __init__(self, root: Path) -> None:
        self.root = root
        super().__init__()

    def new_input(self, location: str) -> PyArrowFile:
        uri = urlparse(location)
        assert uri.scheme == "file" and not uri.netloc, location
        relative = PurePosixPath(uri.path).relative_to(PurePosixPath("/tmp/iceberg-verification") / FIXTURE)
        assert ".." not in relative.parts, location
        return super().new_input(str(self.root.joinpath(*relative.parts)))


def test_v2_simple_append() -> None:
    root = Path(os.environ["ICEBERG_VERIFICATION_DIR"]).resolve().joinpath(*FIXTURE.parts)
    snapshots = json.loads((root / "expected" / "scan.json").read_text())["snapshots"]
    assert snapshots

    table = StaticTable.from_metadata(str(root / "metadata" / "v3.metadata.json"))
    table.io = _ReferenceTableFileIO(root)
    assert table.metadata.format_version == 2
    assert {snapshot.snapshot_id for snapshot in table.snapshots()} == {int(snapshot["snapshot-id"]) for snapshot in snapshots}
    current = table.current_snapshot()
    assert current is not None and current.snapshot_id == int(snapshots[-1]["snapshot-id"])

    expected_schema = pa.schema(
        [
            pa.field("id", pa.int64(), nullable=False),
            pa.field("data", pa.string()),
            pa.field("event_ts", pa.timestamp("us", tz="UTC")),
        ]
    )
    for snapshot in snapshots:
        snapshot_id = int(snapshot["snapshot-id"])
        # The verification oracle uses JSON field IDs and long values encoded as strings.
        expected = Counter((int(row["1"]), row["2"], datetime.fromisoformat(row["3"])) for row in snapshot["rows"])
        scans = [table.scan(snapshot_id=snapshot_id)]
        if snapshot_id == current.snapshot_id:
            scans.append(table.scan())
        for scan in scans:
            data = scan.to_arrow()
            assert data.schema == expected_schema, f"Snapshot {snapshot_id}"
            # File planning order is not guaranteed; the multiset preserves duplicate counts.
            actual = Counter((row["id"], row["data"], row["event_ts"]) for row in data.to_pylist())
            assert actual == expected, f"Snapshot {snapshot_id}"

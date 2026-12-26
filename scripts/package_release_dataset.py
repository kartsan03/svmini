"""Check the training data once more, and pack it for the release.

    python3 scripts/package_release_dataset.py --s1-file train_s1.jsonl --s1-manifest s1_manifest.json \
        --s3-file round_1_sft.jsonl --out-dir dataset

Writes `train_s1.jsonl`, `train_s3_r1.jsonl` for the first `--s3-file`, `train_s3_r2.jsonl` for the second, `NOTICE`,
`DATASET_CARD.md` and `SHA256SUMS.txt`. The data files are copied byte for byte, and every number of the card is counted from them.

Every line goes through the rules of `hygiene_check.py`, as it stands in the file and with its escapes decoded, and every record
through the audit of `check_leakage.py` against all frozen benchmarks. A record that names a teacher model is refused as well. The
manifest, if given, must describe exactly this S1 file.

Exit code 0 means packed. 2 means refused, and then nothing is written.
"""
from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Iterator, Mapping, Sequence
import hashlib
import json
from pathlib import Path
import sys
from typing import Any, NamedTuple

REPO_ROOT = Path(__file__).resolve().parents[1]
for entry in (REPO_ROOT, REPO_ROOT / "scripts"):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

from check_leakage import DEV_SET, add_source_arguments
from hygiene_check import scan_text
from make_charts import MODEL, Refused, require_public

from svmini.constants import BASE_MODEL_ID, RATTLE_COMMIT
from svmini.leakage import RATTLEBENCH, ForbiddenIndex, audit_training_records, read_jsonl

NOTICE = REPO_ROOT / "benchmarks" / "NOTICE"
CARD, SUMS = "DATASET_CARD.md", "SHA256SUMS.txt"
SHOWN = 20
BUCKETS = {
    "pure_antt": "holes in the AnTT libraries, with whole proofs, splits into smaller holes, and the proofs of those",
    "rattle_proof": "contracts, loop invariants and lemmas of Rattle programs",
    "error_fix": "a broken proof, what `antt` said to it, and the proof that `antt` accepts. The broken turn is not trained on",
    "v1_replay": "Lean and tool conversations of the first version",
    "s3_ei": "answers that the model wrote itself and `antt` accepted",
    "s3_error_fix": "a refused answer of the model, what `antt` said to it, and an accepted one",
}


class DataFile(NamedTuple):
    name: str
    data: bytes
    records: list[dict]

    @property
    def sha256(self) -> str:
        return hashlib.sha256(self.data).hexdigest()

    @property
    def buckets(self) -> dict[str, int]:
        return dict(Counter(record["bucket"] for record in self.records).most_common())

    @property
    def checked(self) -> int:
        """Records whose answer `antt` accepted in this project. S1 and S3 use two names for it."""
        return sum(record.get("antt_verified") is True or record.get("verified") is True for record in self.records)


def strings(value: Any) -> Iterator[str]:
    if isinstance(value, str):
        yield value
    elif isinstance(value, Mapping):
        for key, item in value.items():
            yield key
            yield from strings(item)
    elif isinstance(value, list):
        for item in value:
            yield from strings(item)


def read_data(path: Path, name: str) -> DataFile:
    """The records of a file, each of which may be published."""
    data = path.read_bytes()
    records, problems = [], []
    for number, line in enumerate(data.decode("utf-8").split("\n"), 1):
        if not line.strip():
            continue
        record = json.loads(line)
        if not isinstance(record, dict) or not isinstance(record.get("bucket"), str) or not record.get("messages"):
            raise Refused(f"{name}:{number}: a record needs a bucket and messages")
        found = [violation.rule for text in (line, "\n".join(strings(record))) for violation in scan_text(name, text)]
        if record.get("teacher_model"):
            found.append("names a teacher model")
        problems += [f"{name}:{number}: {rule}" for rule in dict.fromkeys(found)]
        records.append(record)
    if problems:
        raise Refused(f"{len(problems)} hygiene violations:\n" + "\n".join(problems[:SHOWN]))
    if not records:
        raise Refused(f"{name}: no records")
    return DataFile(name, data, records)


def check_manifest(manifest: Mapping, s1: DataFile) -> None:
    counted = {name: item["count"] for name, item in manifest["buckets"].items()}
    if manifest["train_sha256"] != s1.sha256 or manifest["records"] != len(s1.records) or counted != s1.buckets:
        raise Refused("--s1-manifest describes another file than --s1-file")


def check_leaks(files: Sequence[DataFile], index: ForbiddenIndex) -> None:
    for file in files:
        report = audit_training_records(file.records, index)
        if not report.passed:
            shown = "\n".join(f"LEAK {item.record}: {item.reason}: {item.detail}" for item in report.violations[:SHOWN])
            raise Refused(f"{file.name}: {len(report.violations)} leaks\n{shown}")


def bucket_table(file: DataFile) -> str:
    rows = [
        f"| `{name}` | {count} | {100 * count / len(file.records):.1f}% | {BUCKETS.get(name, 'see `kind`')} |"
        for name, count in file.buckets.items()
    ]
    return "\n".join(["| Bucket | Records | Share | What |", "| --- | --- | --- | --- |", *rows])


def dataset_card(files: Sequence[DataFile], index: ForbiddenIndex, manifest: Mapping | None) -> str:
    s1, *rounds = files
    known = {json.dumps(record, sort_keys=True) for record in s1.records}
    total = sum(len(file.records) for file in files)
    pinned = sum(str(record.get("verification_source", "")).startswith("pinned_rattle") for record in s1.records)
    ports = sum("/third_party/" in str(record.get("path", "")) for file in files for record in file.records)
    size = f" Under the tokenizer of the base model it has {manifest['tokens']['total']:,} tokens." if manifest else ""
    configs = [
        line for file in files
        for line in (f"- config_name: {file.name.removeprefix('train_').removesuffix('.jsonl')}", "  data_files:", "  - split: train", f"    path: {file.name}")
    ]
    parts = [
        "\n".join(["---", "license: apache-2.0", "language:", "- en", "tags:", *(f"- {tag}" for tag in ("rattle", "antt", "theorem-proving", "formal-verification", "lean4")), "configs:", *configs, "---"]),
        f"# {MODEL} v2: training data",
        f"The {total} conversations that {MODEL} v2 was trained on, from {BASE_MODEL_ID}. No row was written by a teacher model: the number of "
        "teacher models is 0. The proofs come from open source libraries, from the first version of this project, and from the model itself, "
        "where only answers that the checker accepted were kept.",
        "\n".join(["| File | Records | SHA-256 |", "| --- | --- | --- |", *(f"| `{file.name}` | {len(file.records)} | `{file.sha256}` |" for file in files)]),
        f"## `{s1.name}`",
        f"{len(s1.records)} records. All but the bucket `v1_replay` are cut from Rattle at `{RATTLE_COMMIT}`.{size}",
        bucket_table(s1),
        f"`antt` accepted the answer of {s1.checked} records in this project (`antt_verified`). {pinned} more are proofs of Rattle programs. Their goals exist "
        "only in a full Rattle build, so they are taken from the pinned commit as they stand and were not checked again. `verification_source` "
        "says for each record what its answer rests on.",
    ]
    for number, file in enumerate(rounds, 1):
        repeated = sum(json.dumps(record, sort_keys=True) in known for record in file.records)
        parts += [
            f"## `{file.name}`",
            f"{len(file.records)} records of round {number} of training on the model's own answers. {repeated} of them are repeated from `{s1.name}`, so that the "
            f"model does not forget them. The other {len(file.records) - repeated} are new.",
            bucket_table(file),
        ]
    parts += [
        "## Decontamination",
        f"The audit of `scripts/check_leakage.py` found 0 leaks in these {total} records. It refuses a record if its source file, its name or its statement is that of a "
        "frozen task: ProofBench, fwmu/rat-sdk, the 150 holes of dev_150 and the 1000 of RattleBench-1000. Statements are compared as text, up to renaming "
        f"of bound variables, and by 6-token n-grams, with {len(index.canonical)} frozen statements. The audit reads texts, so it cannot find a task that was "
        "stated in quite another way.",
        "## License",
        f"Apache-2.0, like Rattle. {ports} records quote files under a `third_party` folder of Rattle. Those are ports, and the licence of each project stands "
        "next to them in the Rattle repository, such as MIT for cubical. Keep these notices if you pass the data on. See `NOTICE`.",
        f"Check the files with `sha256sum -c {SUMS}`.",
    ]
    return "\n\n".join(parts) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--s1-file", type=Path, required=True)
    parser.add_argument("--s3-file", type=Path, action="append", default=[], help="training file of a round of S3, in order; may be repeated")
    parser.add_argument("--s1-manifest", type=Path, help="written by build_s1_corpus.py")
    parser.add_argument("--out-dir", type=Path, required=True, help="a new or empty folder")
    add_source_arguments(parser)
    args = parser.parse_args(argv)
    try:
        if args.out_dir.exists() and any(args.out_dir.iterdir()):
            raise Refused(f"{args.out_dir.name} is not empty")
        files = [read_data(args.s1_file, "train_s1.jsonl")]
        files += [read_data(path, f"train_s3_r{number}.jsonl") for number, path in enumerate(args.s3_file, 1)]
        manifest = json.loads(args.s1_manifest.read_text(encoding="utf-8")) if args.s1_manifest else None
        if manifest is not None:
            check_manifest(manifest, files[0])
        index = ForbiddenIndex.build(args.rattle_dir, args.proofbench_dir, args.rat_sdk_dir, read_jsonl(DEV_SET), read_jsonl(RATTLEBENCH))
        check_leaks(files, index)
        texts = {"NOTICE": NOTICE.read_text(encoding="utf-8"), CARD: dataset_card(files, index, manifest)}
        require_public(texts)
        packed = {file.name: file.data for file in files} | {name: text.encode("utf-8") for name, text in texts.items()}
        packed[SUMS] = "".join(f"{hashlib.sha256(data).hexdigest()}  {name}\n" for name, data in sorted(packed.items())).encode("utf-8")
        args.out_dir.mkdir(parents=True, exist_ok=True)
        for name, data in packed.items():
            (args.out_dir / name).write_bytes(data)
    except (OSError, ValueError, KeyError) as error:
        print(f"package_release_dataset: {type(error).__name__}: {error}", file=sys.stderr)
        return 2
    print(f"{sum(len(file.records) for file in files)} records, 0 leaks, 0 hygiene violations")
    print(packed[SUMS].decode("utf-8"), end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

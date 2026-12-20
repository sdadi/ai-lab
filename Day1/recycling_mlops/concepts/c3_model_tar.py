"""
c3_model_tar.py - what is inside model.tar.gz, and how a "score card" is read from it.

RUN:  python concepts/c3_model_tar.py      (standard Python only, no AWS, free)

THE IDEA
    At the end of a training job, train.py writes files into /opt/ml/model.
    SageMaker packs that folder into ONE file, model.tar.gz, and puts it in S3.
    Later, two different programs open that file just to read eval_metrics.json:
      - the notebook's score-card cell (step 8), and
      - the referee, compare_model_metrics.py (step 14).
    This demo builds a small look-alike model.tar.gz in a temp folder and does the same.
"""
import json
import tarfile
import tempfile
from pathlib import Path

work = Path(tempfile.mkdtemp())
model_dir = work / "model"                      # plays the role of /opt/ml/model
(model_dir / "code").mkdir(parents=True)

# The main files train.py writes (the weights are a tiny fake here; the real ones are ~340 MB)
(model_dir / "model.safetensors").write_bytes(b"\x00" * 2048)
(model_dir / "config.json").write_text(json.dumps({"id2label": {"0": "aluminium", "4": "glass"}}))
(model_dir / "preprocessor_config.json").write_text(json.dumps({"size": {"height": 224, "width": 224}}))
(model_dir / "eval_metrics.json").write_text(json.dumps({"loss": 2.24, "accuracy": 0.4375, "macro_f1": 0.3785}))
(model_dir / "labels.json").write_text(json.dumps({"labels": ["aluminium", "...", "takeaway cups"]}))
(model_dir / "code" / "inference.py").write_text("def model_fn(model_dir): ...\n")
(model_dir / "code" / "requirements.txt").write_text("huggingface_hub>=0.19.3,<0.26\n")

# What SageMaker does after training: pack the folder into model.tar.gz
archive = work / "model.tar.gz"
with tarfile.open(archive, "w:gz") as tar:
    for path in sorted(model_dir.rglob("*")):
        if path.is_file():
            tar.add(path, arcname=str(path.relative_to(model_dir)))

print("=== inside model.tar.gz ===")
with tarfile.open(archive, "r:gz") as tar:
    for member in tar.getmembers():
        print(f"  {member.name:<28} {member.size:>6} bytes")

# What the score-card cell and the referee do: find eval_metrics.json and read it
with tarfile.open(archive, "r:gz") as tar:
    for member in tar.getmembers():
        if member.name.endswith("eval_metrics.json"):
            score_card = json.loads(tar.extractfile(member).read().decode("utf-8"))
            break

print("\n=== the score card read back from the archive ===")
print(score_card)
print(f"accuracy {score_card['accuracy']} = {score_card['accuracy']*128:.0f} of 128 exam photos right")

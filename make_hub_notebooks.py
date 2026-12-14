"""Generate the JupyterHub variants of the session notebooks.

Each *_hub.ipynb detects where it runs: on the UNISTRA JupyterHub it works in
~/DLAA_2025, on Google Colab it mounts Drive as the original notebooks do.
Usage: python make_hub_notebooks.py
"""
import json

DRIVE_TIME_SERIES = """# Works both on Google Colab and on the JupyterHub.
import os
try:
    from google.colab import drive  # Colab only
    drive.mount("/content/drive")
    os.chdir("/content/drive/My Drive/DLAA_2025")
except ImportError:  # JupyterHub: the repository is cloned in the home directory
    os.chdir(os.path.expanduser("~/DLAA_2025"))
print(os.getcwd())
print(sorted(os.listdir(".")))
"""

DRIVE_CHECK = """# Works both on Google Colab and on the JupyterHub.
import os
try:
    from google.colab import drive  # Colab only
    drive.mount("/content/drive")
    os.chdir("/content/drive/My Drive/DLAA_2025/qwen2.5-0.5b-instruct-lora-output")
except ImportError:  # JupyterHub
    os.chdir(os.path.expanduser("~/DLAA_2025/qwen2.5-0.5b-instruct-lora-output"))
print(os.getcwd())
print(sorted(os.listdir(".")))
"""

HEAD_CELL = """# first lines of the dataset
with open("dataset.jsonl") as f:
    for i, line in enumerate(f):
        print(line[:400])
        if i == 1:
            break
"""

TRAINER_SHIM = """# transformers >= 5 renamed Trainer(tokenizer=...) to processing_class=...
import transformers

_trainer_tokenizer = (
    {"processing_class": tokenizer}
    if int(transformers.__version__.split(".")[0]) >= 5
    else {"tokenizer": tokenizer}
)
"""

LIST_OUTPUT = """print(os.path.abspath(OUTPUT_DIR))
print(sorted(os.listdir(OUTPUT_DIR)))
"""


def set_src(cell, text):
    cell["source"] = text.splitlines(keepends=True)


def clean(nb):
    nb["metadata"].pop("colab", None)
    nb["metadata"].pop("accelerator", None)
    for cell in nb["cells"]:
        for key in ("colab", "executionInfo", "outputId"):
            cell.get("metadata", {}).pop(key, None)
        if cell["cell_type"] == "code":
            cell["outputs"] = []
            cell["execution_count"] = None


def find(nb, needle, cell_type="code"):
    hits = [c for c in nb["cells"] if cell_type == c["cell_type"] and needle in "".join(c["source"])]
    assert len(hits) == 1, f"{needle!r}: {len(hits)} matches"
    return hits[0]


def dedent(cell, n=4):
    cell["source"] = [
        (line[n:] if line.startswith(" " * n) else line)
        for line in "".join(cell["source"]).splitlines(keepends=True)
    ]


def build_time_series():
    nb = json.load(open("time_series.ipynb"))
    clean(nb)
    set_src(find(nb, "google.colab"), DRIVE_TIME_SERIES)
    set_src(find(nb, "!head dataset.jsonl"), HEAD_CELL)
    set_src(find(nb, "%cd qwen2.5-0.5b-instruct-lora-output"), LIST_OUTPUT)

    trainer_cell = find(nb, "training_args = TrainingArguments(")
    src = "".join(trainer_cell["source"])
    assert "logging_dir=" in src and "    tokenizer=tokenizer,\n" in src
    src = src.replace(
        '    logging_dir=f"{OUTPUT_DIR}/logs",\n',
        "",
    ).replace(
        "    tokenizer=tokenizer,\n",
        "    **_trainer_tokenizer,\n",
    )
    set_src(trainer_cell, TRAINER_SHIM + "\n" + src)

    json.dump(nb, open("time_series_hub.ipynb", "w"), indent=1, ensure_ascii=False)
    print("time_series_hub.ipynb written")


def build_check_training():
    nb = json.load(open("check_training.ipynb"))
    clean(nb)
    set_src(find(nb, "google.colab"), DRIVE_CHECK)

    for cell in nb["cells"]:
        src = "".join(cell["source"])
        if "nli_tokenizer.encode_plus(" in src:
            set_src(
                cell,
                src.replace(
                    "nli_tokenizer.encode_plus(premise, hypothesis,",
                    "nli_tokenizer(premise, hypothesis,",
                ),
            )

    json.dump(nb, open("check_training_hub.ipynb", "w"), indent=1, ensure_ascii=False)
    print("check_training_hub.ipynb written")


def build_ts_dataset():
    nb = json.load(open("ts_dataset.ipynb"))
    clean(nb)
    set_src(find(nb, "google.colab"), DRIVE_TIME_SERIES)

    # two cells are indented at top level in the original: keep them on the hub too
    for cell in nb["cells"]:
        joined = "".join(cell["source"])
        first = joined.splitlines()[0] if joined.splitlines() else ""
        if cell["cell_type"] == "code" and first.startswith("    ") and joined.strip():
            dedent(cell)

    json.dump(nb, open("ts_dataset_hub.ipynb", "w"), indent=1, ensure_ascii=False)
    print("ts_dataset_hub.ipynb written")


build_time_series()
build_check_training()
build_ts_dataset()

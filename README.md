# DLAA_2025
Source files for the practical session on time series of the summer school "Deep Learning and applications 2025"( https://indico.math.cnrs.fr/event/14421/ )

## What you need

A GPU, and one of the two platforms below. The session itself is two notebooks:
fine-tune a small LLM, then look at what the fine-tuning did.

| file | what it does | run it during the session? |
|---|---|---|
| `time_series.ipynb` / `time_series_hub.ipynb` | LoRA fine-tuning of Qwen2.5-0.5B-Instruct on `dataset.jsonl` (60 steps, ~2 min on GPU) | yes |
| `check_training.ipynb` / `check_training_hub.ipynb` | diagnostic plots of that fine-tuning, writes `plotdiag/` | yes, after the training |
| `ts_dataset.ipynb` / `ts_dataset_hub.ipynb` | bonus: how `dataset.jsonl` was generated through an OpenAI-compatible API | **no** (see below) |
| `slides/mini_llm.py` | toy LLM trained from scratch | no, for reading |

The files without `_hub` are the Google Colab versions, the `_hub` ones run on the
UNISTRA JupyterHub. The content is otherwise identical.

Do **not** run `ts_dataset*.ipynb`: it needs a `TEXTSYNTH_API_KEY` and it rewrites
`dataset.jsonl`. It is kept in the repository to show how the dataset was built.

## Option A — Google Colab

1. At the root of your Google Drive, create a folder named `DLAA_2025`.
2. Copy `dataset.jsonl`, `time_series.ipynb` and `check_training.ipynb` into it.
3. In Google Drive, open `time_series.ipynb` with Google Colab. You may have to install
   the Colaboratory extension first (right click on the `.ipynb` file, open with...,
   additional apps, search for "colaboratory", install).
4. Activate the GPU: `Runtime > Change runtime type > T4 GPU`
   ![colab_config.png](slides/colab_config.png)
5. Execute the notebook cell by cell. You will be asked once to grant access to your
   Google Drive: allow read **and** write access to files.

Then open `check_training.ipynb` the same way.

## Option B — UNISTRA JupyterHub

1. Open https://jupyterhub.apps.ia-staging.paas.unistra.fr and sign in with your
   UNISTRA account (CAS).
2. Get the files: `File > New > Terminal`, then

   ```bash
   git clone https://github.com/phelluy/DLAA_2025.git
   cd DLAA_2025
   ```

3. Open `time_series_hub.ipynb` from the file browser.
4. `Run > Run All Cells` (or step by step, as in the session).

Nothing to install: the environment already has `torch` with CUDA, `transformers`,
`peft`, `datasets`, `sentence-transformers`, `matplotlib` and `scikit-learn`. The first
cell prints `(True, 'NVIDIA L40S')`; `torch.cuda.is_available()` must be `True`.

The `_hub` notebooks detect where they run: on the JupyterHub they work in
`~/DLAA_2025`, and if you open them on Colab they mount your Drive instead.

## What you should see

- the training writes `qwen2.5-0.5b-instruct-lora-output/`: checkpoints 20, 40 and 60
  with the LoRA adapters, `evaluation_avant.json` and one
  `evaluation_checkpoint-XX.json` per evaluation;
- the check notebook writes `qwen2.5-0.5b-instruct-lora-output/plotdiag/case_0..4.png`,
  one figure per test example, gold description versus generated one;
- the semantic similarity goes from roughly 0.5-0.7 before training to about 0.96 after.

Timing on an L40S: ~2 min for the training (45 training examples, 60 steps), ~2-3 min
for the check. The very first run also downloads Qwen2.5-0.5B (~1 GB),
`all-MiniLM-L6-v2` and a small NLI model.

## Good to know

- The notebook keeps only 50 examples (`nb_samples = 50`) and stops after 60 steps
  (`max_steps = 60`): this is deliberate, the goal is to see the effect of fine-tuning,
  not to train a good model.
- `transformers >= 5` renamed `Trainer(tokenizer=...)` to `Trainer(processing_class=...)`.
  The `_hub` notebooks handle both 4.x and 5.x, the Colab ones assume 4.x.
- If you are on a machine with a 16 GB GPU and no Colab, the `_hub` notebooks almost work
  as they are: the only cell to adapt is the one that chooses the working directory.

## Bonus

- `ts_dataset.ipynb`: how the dataset was generated through OpenAI-compatible API calls
  (needs an API key, not part of the session).
- `slides/mini_llm.py`: how to train a toy LLM from scratch.
- `make_hub_notebooks.py`: generates the `_hub` notebooks from the Colab ones; rerun it
  after editing the originals.

## License

All the code and documents in this repository can be use freely. If you use them you can cite the associated paper:

```bibtex
@article{boileau2025towards,
  title={Towards Interpretable Time Series Foundation Models},
  author={Boileau, Matthieu and Helluy, Philippe and Pawlus, J{\'e}r{\'e}my and Vyetrenko, Svitlana},
  journal={arXiv preprint arXiv:2507.07439},
  year={2025}
}
```

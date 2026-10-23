# Environment setup (Python 3.14 + venv + requirements)

Tested on Ubuntu 22.04, whose system Python is 3.10. This project needs a newer Python
(`pandas==3.0.3` requires Python >= 3.11, and the pinned packages were verified on 3.14).
The steps below install Python 3.14 **without touching the system Python**, using
[uv](https://docs.astral.sh/uv/). No `sudo` is needed.

Run everything from the project root (e.g. `~/Desktop/TreeSpecies`).

## 1. Install uv (once per machine)

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
source ~/.bashrc        # or open a new terminal
uv --version
```

This installs only the `uv` program into `~/.local/bin`. Python versions it downloads go to
`~/.local/share/uv/python/`.

## 2. Create the virtual environment (once per project)

```bash
uv venv --python 3.14 .venv
```

uv downloads Python 3.14 if it is not already on the machine and builds `.venv/` from it.
Add `.venv` to `.gitignore` if it is not there already.

## 3. Activate it (every new terminal)

```bash
cd ~/Desktop/TreeSpecies
source .venv/bin/activate
python --version        # should print Python 3.14.x
```

The prompt starts with `(.venv)` while it is active. Leave it with `deactivate`.

## 4. Install the requirements (once, or after requirements.txt changes)

```bash
uv pip install -r requirements.txt
```

Check that it worked:

```bash
python -c "import pandas; print(pandas.__version__)"     # 3.0.3
```

## 5. Credentials (only for the Sentinel-2 download scripts)

```bash
cp .env.example .env
```

Then fill in `CDSE_CLIENT_ID` and `CDSE_CLIENT_SECRET` (see the main README, step 1).
Not needed to run the models on the data that comes in `raw_inputs.zip`.

## 6. Data

With `raw_inputs.zip` next to `setup_data.sh` in the project root:

```bash
bash setup_data.sh
```

Then continue with the reproduction steps in the main `README.md`.

## Gotchas

- **Use `python -m pip`, not bare `pip`.** A venv made by `uv venv` has no `pip` command, so
  typing `pip` falls through to another pip on your PATH (for example `~/.local/bin/pip`,
  which belongs to the system Python 3.10). That one tries to install into your user
  directory and fails with `Could not find a version that satisfies the requirement pandas==3.0.3`.
  Either use `uv pip install ...` or `python -m pip install ...`, both of which target the
  active venv.
- **Install from a file with `-r`.** `pip install requirements.txt` looks for a package
  literally named `requirements.txt`; it must be `-r requirements.txt`.
- **Check the venv is active** before installing: the prompt shows `(.venv)` and
  `which python` points to `.../TreeSpecies/.venv/bin/python`.
- **`.venv` was created in the wrong place** (for example `python -m venv .` filled the
  project folder with `bin/`, `lib/`, `include/`, `pyvenv.cfg`): remove only those entries,
  never `rm -rf .`, then create `.venv` as in step 2.
- **A different Python version:** `uv venv --python 3.12 .venv` also works (the original
  project ran on 3.12); if a package fails to install there, use 3.14 as pinned.
- **Starting over:** `deactivate; rm -rf .venv`, then repeat steps 2 to 4.
- **Removing uv later:** `uv cache clean`, `uv python uninstall 3.14`, then delete the
  `uv` binaries in `~/.local/bin`.

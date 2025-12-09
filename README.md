# ReinforcementLearningProject
[![Ruff](https://github.com/mxs01/ReinforcementLearningProject/actions/workflows/ruff.yml/badge.svg?branch=main)](https://github.com/mxs01/ReinforcementLearningProject/actions/workflows/ruff.yml)

## Get Started

### MacOS
```
mkdir -p ~/miniconda3
curl https://repo.anaconda.com/miniconda/Miniconda3-latest-MacOSX-arm64.sh -o ~/miniconda3/miniconda.sh
bash ~/miniconda3/miniconda.sh -b -u -p ~/miniconda3
rm ~/miniconda3/miniconda.sh
```

### Linux
```
mkdir -p ~/miniconda3
wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh -O ~/miniconda3/miniconda.sh
bash ~/miniconda3/miniconda.sh -b -u -p ~/miniconda3
rm ~/miniconda3/miniconda.sh
```

As soon as you've installed miniconda, you have to create the environment `rl_project` with this command:

```
conda env create -f conda_env_<os>.yaml
```

For the local development you have to also install 
```
pip install -e ".[dev]"
```
to get all dev dependencies.

## Linting
We are using `ruff` with the Google style guide for linting.

### Git Hook
We only allow commits with linted and formatted code. Therefore we rely on git pre-hooks which lint and auto-format the code changes. If the linting process fails, the commit is **aborted**.

### Github Actions
We are also using Github Actions to fully ensure that branches can only be merged into main if the workflow succesfully exited. Otherwise the merge is blocked.


### Tests
We are using pytest to do basic unit and integration tests for the individual components. We have decided to apply a basic TDD in order to assure the correctness of the code, before we start a time intensive training on the cluster.

If you add code to one of the following subtypes:
- replay_buffer

Add a test suite, which ensures the correctness of the new implementation. The file has to be named after the pattern `test_<filename>.py` and each function in this file needs the prefix `test_`.


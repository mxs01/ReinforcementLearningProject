# ReinforcementLearningProject

[![Code Quality](https://github.com/mxs01/ReinforcementLearningProject/actions/workflows/qa.yml/badge.svg)](https://github.com/mxs01/ReinforcementLearningProject/actions/workflows/qa.yml)

## Description
This repository contains the code for the Reinforcement Learning Project from group "maximum_dosage". The final report can be found in the folder `report`.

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

We use `ruff` for linting and formatting.

Before merging into `main`, run:

```bash
ruff check . --fix # checks linting rules
ruff format . # autoformats the code
```


 Github ActionsWe are also using Github Actions to fully ensure that branches can only be merged into main if the workflow succesfully exited. Otherwise the merge is blocked.

### Tests

We are using pytest to do basic unit and integration tests for the individual components. We have decided to apply a basic TDD in order to assure the correctness of the code, before we start a time intensive training on the cluster.

If you add code to one of the following subtypes:

- replay_buffer

Add a test suite, which ensures the correctness of the new implementation. The file has to be named after the pattern `test_<filename>.py` and each function in this file needs the prefix `test_`.

## Hockey Environment

### State

| field                       | meaning                                                                            |
| --------------------------- | ---------------------------------------------------------------------------------- |
| player 1 X                  | The X position of player 1                                                         |
| player 1 Y                  | The Y position of player 1                                                         |
| player 1 angle              | Angle of player 1                                                                  |
| player 1 linear velocity    | Linear velocity of player 2                                                        |
| player 1 angular velocity   | Angular velocity of player 2                                                       |
| player 2 X                  | The X position of player 2                                                         |
| player 2 Y                  | The Y position of player 2                                                         |
| player 2 angle              | Angle of player 2                                                                  |
| player 2 linear velocity    | Linear velocity of player 2                                                        |
| player 2 angular velocity   | Angular velocity of player 2                                                       |
| puck X                      | The X position of the puck                                                         |
| puck Y                      | The Y position of the puck                                                         |
| linear velocity of the puck | The linear velocity of the puck                                                    |
| time left player 1          | Time left before the puck is shot automatically from player 1 (nur keep_mode=True) |
| time left player 2          | Time left before the puck is shot automatically from player 2 (nur keep_mode=True) |

### Action

The hockey env expects a **4D action** with the following entries:

| field  | description                                             |
| ------ | ------------------------------------------------------- |
| fX     | force in x direction player 1                           |
| fY     | force in Y direction player 1                           |
| torque | torque of the action player 1                           |
| shoot1 | counter to shoot puck if > 0.5 (only if keep_mode=True) |

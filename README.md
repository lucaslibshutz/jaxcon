# JAXCon: JAX-based Robot Controllers

<p align="center">
  <img src="./docs/assets/jaxConLogo_light.png#gh-light-mode-only" width="30%" />
  <img src="./docs/assets/jaxConLogo_dark.png#gh-dark-mode-only" width="30%" />
  </a>
</p>

**JAXCon** is a suite of controllers implemented in [`JAX`](https://github.com/jax-ml/jax) using [`JAXSim`](https://github.com/ami-iit/jaxsim) for utility handling.

> [!IMPORTANT]
> This library is still in an early development phase. The API has not been finalized.

## Installation

<details>
<summary> With <code>conda</code> for contributing</summary>

Install the project with [`conda`][conda] via:

```bash
conda env create -f environment.yml
```

Once this is finished, then activate the environment in editable mode.
```bash
conda activate jaxcon
pip install --no-deps -e .
```

</details>

<details>
<summary> With <code>pixi</code> for contributing</summary>

Install the project with [`pixi`][pixi] via:

```bash
pixi install
```

</details>

[conda]: https://anaconda.org/
[pixi]: https://pixi.sh/

## Example usage

To see examples of how the library should be used, see the README file [here](./scripts/README.md). 

## Credits

The control algorithms implemented in this library are based on the work done in the [Nava et al., 2017][MAIN_PAPER] paper, which describes the theoretical background of how the controllers are formulated and proofs of their stability.

[MAIN_PAPER]: https://arxiv.org/pdf/1603.04178

The paper is cited as follows:

```bibtex
@misc{nava2017stabilityanalysisdesignmomentumbased,
      title={Stability Analysis and Design of Momentum-based Controllers for Humanoid Robots}, 
      author={Gabriele Nava and Francesco Romano and Francesco Nori and Daniele Pucci},
      year={2017},
}
```

Furthermore, for a more detailed description of the exact algorithms implemented in this library, see the [`JAXCon` wiki](https://github.com/ami-iit/jaxcon/wiki).

## People


| [Lucas Libshutz][ll] | [Alessandro C.][ac] | [Carlotta Sartore][cs] |
| :------------------: | :-----------------: | :--------------------: |
| <img src="https://github.com/lucaslibshutz.png" width="180"> | <img src="https://github.com/xela-95.png" width="180"> | <img src="https://github.com/carlottasartore.png" width="180"> |

[ll]: https://github.com/lucaslibshutz
[ac]: https://github.com/xela-95
[cs]: https://github.com/carlottasartore
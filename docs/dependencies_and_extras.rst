Dependencies And Extras
=======================

The base install intentionally keeps runtime dependencies small:

- `numpy`

The `dev` extra installs the local contributor toolchain:

- `build`
- `mypy`
- `pre-commit`
- `pytest`
- `pytest-cov`
- `ruff`
- `sphinx`
- `sphinx-rtd-theme`
- `twine`
- `uv`

Install it with:

.. code-block:: bash

   pip install -e ".[dev]"

The `viz` extra installs plotting support for the optional 2-D example:

.. code-block:: bash

   pip install -e ".[viz]"

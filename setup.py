import setuptools

with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

setuptools.setup(
    name = "scdynomics",
    version = "v0.0.1-alpha1",
    author = "JackSSk",
    author_email = "g.yu@lmu.de, gyu17@alumni.jh.edu",
    description = "scDynOmics Alpha Ver",
    long_description = long_description,
    long_description_content_type = "text/markdown",
    url = "https://github.com/KlughammerLab/scDynOmics",
    project_urls = {"Bug Tracker": "TBD",},
    packages = setuptools.find_packages(exclude=["docs", "docs.*"]),
    classifiers = [
                    'Programming Language :: Python :: 3',
                    'License :: OSI Approved :: Apache License Version 2.0',
                    'Operating System :: OS Independent',
                    ],
    python_requires = ">=3.11",
    install_requires = [
        "hdf5plugin >= 4.3.0",
        "h5py >= 3.10.0",
        "intervaltree >= 3.1.0",
        "scanpy >= 1.9.6",
        "anndata >= 0.10.3",
        "torch >= 2.6.0",
        "pytorch_lightning >= 2.2.0",
        "torchmetrics >= 1.6.1",
        "captum >= 0.8.0",
        "pandas >= 2.2.0",
        "numpy >= 1.26.4",
        "scipy >= 1.11.4",
        "scib >= 1.1.5"
    ],
)

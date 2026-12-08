#!/usr/bin/env python
from setuptools import setup, find_packages
import pytransform3d


if __name__ == "__main__":
    with open("README.md", "r") as f:
        long_description = f.read()
    setup(name="pytransform3d",
          version=pytransform3d.__version__,
          author='Alexander Fabisch',
          author_email='afabisch@googlemail.com',
          url='https://github.com/dfki-ric/pytransform3d',
          description='3D transformations for Python',
          long_description=long_description,
          long_description_content_type="text/markdown",
          classifiers=[
              "Programming Language :: Python :: 3",
              "Programming Language :: Python :: 3 :: Only",
              "Programming Language :: Python :: 3.10",
              "Programming Language :: Python :: 3.11",
              "Programming Language :: Python :: 3.12",
              "Programming Language :: Python :: 3.13",
              "Programming Language :: Python :: 3.14",
              "License :: OSI Approved :: BSD License",
              "Operating System :: OS Independent",
              "Topic :: Scientific/Engineering :: Mathematics",
              "Topic :: Scientific/Engineering :: Visualization",
          ],
          license='BSD-3-Clause',
          packages=find_packages(),
          python_requires=">=3.10",
          install_requires=["numpy", "scipy", "matplotlib", "lxml"],
          extras_require={
              "all": ["pydot", "trimesh", "pycollada", "open3d"],
              "doc": ["numpydoc", "sphinx", "sphinx-gallery",
                      "pydata-sphinx-theme", "sphinxcontrib.video"],
              "test": ["pytest", "pytest-cov"]
          }
          )

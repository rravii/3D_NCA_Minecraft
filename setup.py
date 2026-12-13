import io
import os
import re

from setuptools import find_packages
from setuptools import setup
from os import path


this_directory = path.abspath(path.dirname(__file__))
with open(path.join(this_directory, 'README.md'), encoding='utf-8') as f:
    long_description = f.read()

setup(
    name="artefact_nca",
    version="0.1.0",
    url="https://github.com/kragniz/cookiecutter-pypackage-minimal",
    license='MIT',

    author="Shyam Sudhakaran",
    author_email="shyamsnair@protonmail.com",

    description="Growing 3D Artefacts with Neural Cellular Automata, retrained from scratch",

    long_description=long_description,
    long_description_content_type="text/markdown",

    packages=find_packages(exclude=('tests',)),

    install_requires=[
        # versions tested with Python 3.8 (see README); no Minecraft / gRPC needed any more
        'numpy==1.21.6',
        'nbtlib==1.12.0',
        'torch>=1.13',
        'hydra-core==1.1.0rc1',
        'omegaconf==2.1.0rc1',
        'pydantic',
        'attrs',
        'loguru',
        'tensorboard==2.4.0',
        'matplotlib',
        'einops',
        'tqdm',
        'pyyaml',
        'pillow',
        'click',
        'ipython==7.23.1',
        'ipywidgets',
        'ipython-genutils==0.2.0',
        'wcwidth',
        'ptyprocess==0.6.0',
        'pytz',
        'requests',
        'torchsummaryX'
    ],

    include_package_data=True,

    classifiers=[
        'License :: OSI Approved :: MIT License',
        'Programming Language :: Python',
        'Programming Language :: Python :: 3.8',
    ],
)

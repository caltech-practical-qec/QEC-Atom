import os

import numpy as np
from Cython.Build import cythonize
from setuptools import Extension, setup

simulation_dir = os.path.join("src", "qec_atom", "simulation")
loss_dir = os.path.join(simulation_dir, "loss_writer")
full_dir = os.path.join(simulation_dir, "full_shot_sampler")

ext_loss_writer = Extension(
    name="qec_atom.simulation.loss_writer.loss_writer",
    sources=[
        os.path.join(loss_dir, "loss_writer.pyx"),
        os.path.join(loss_dir, "loss_writer_core.cpp"),
    ],
    include_dirs=[np.get_include(), loss_dir],
    language="c++",
    extra_compile_args=["-std=c++17", "-O3"],
    extra_link_args=[],
)

ext_tableau_sampler = Extension(
    name="qec_atom.simulation.full_shot_sampler.tableau_sampler",
    sources=[os.path.join(full_dir, "tableau_sampler.pyx")],
    include_dirs=[np.get_include(), loss_dir],
    language="c++",
    extra_compile_args=["-std=c++17", "-O3"],
    extra_link_args=[],
)

setup(
    ext_modules=cythonize(
        [ext_loss_writer, ext_tableau_sampler],
        language_level="3",
        compiler_directives={"boundscheck": False, "wraparound": False},
        build_dir="build/cython",
        include_path=["src"],
    ),
)

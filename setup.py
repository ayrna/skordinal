"""Setup script for skordinal."""

from setuptools import setup
from setuptools.command.build_ext import build_ext


class BuildExt(build_ext):
    """Drop GCC/Clang-only options when compiling with MSVC."""

    def build_extensions(self):
        if self.compiler.compiler_type == "msvc":
            for ext in self.extensions:
                ext.extra_compile_args = [
                    a for a in ext.extra_compile_args if not a.startswith(("-W", "-f"))
                ]
                ext.libraries = [lib for lib in ext.libraries if lib != "m"]
        super().build_extensions()


setup(cmdclass={"build_ext": BuildExt})

from setuptools import setup, find_packages

setup(
    name="helix_v2x",
    version="1.0.0",
    description="HELIX V2X messaging simulator: J2735-style BSM/SRM construction, "
                 "geofenced preemption triggering, and mock RSU verification.",
    packages=find_packages(exclude=["tests*", "examples*"]),
    python_requires=">=3.9",
)

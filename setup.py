from setuptools import setup

setup(
    name="cleaver",
    version="2.0.0",
    packages=[
        "cleaver",
        "cleaver.descriptors",
        "cleaver.preprocessing",
        "cleaver.training",
        "cleaver.evaluation",
        "cleaver.deployment",
        "cleaver.models",
    ],
    package_dir={"cleaver": "."},
    include_package_data=True,
)

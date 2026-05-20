"""Setup script for AutonomousAgent."""
from setuptools import setup, find_packages

setup(
    name="autonomous-agent",
    version="1.0.0",
    description="Multi-agent AI workflow automation engine",
    author="AutonomousAgent Team",
    license="MIT",
    packages=find_packages(where="src"),
    package_dir={"": "src"},
    python_requires=">=3.11",
    install_requires=[
        "pydantic>=2.5.0",
        "typer>=0.9.0",
        "rich>=13.7.0",
        "httpx>=0.25.0",
        "pyyaml>=6.0.1",
        "anyio>=4.2.0",
        "python-dotenv>=1.0.0",
    ],
    extras_require={
        "dev": [
            "pytest>=7.4.0",
            "pytest-asyncio>=0.23.0",
        ],
    },
    entry_points={
        "console_scripts": [
            "autonomous-agent=main:app",
        ],
    },
)

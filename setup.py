from setuptools import setup, find_packages

setup(
    name='marl_crypto_market',
    version='0.1',
    description='Multi-Agent Reinforcement Learning for Crypto Market Simulation',
    author='CX 4230 Team',
    author_email='',  # Add your email if desired
    packages=find_packages(include=['src', 'src.*']),  # Explicitly include src directory
    package_dir={'': '.'},  # Root directory for packages
    python_requires='>=3.8',  # Specify minimum Python version
    install_requires=[
        'gym>=0.21.0',
        'numpy>=1.21.0',
        'pandas>=1.3.0',
        'matplotlib>=3.4.0',
        'stable-baselines3>=2.0.0',
        'ray[rllib]>=2.0.0',
        'scipy>=1.7.0',
        'torch>=1.10.0',
        'yfinance>=0.1.70',
        'tensorboard>=2.10.0'  # For logging training metrics
    ],
    extras_require={
        'dev': [
            'pytest>=6.0',
            'black>=22.0',
            'flake8>=4.0'
        ]
    },
    entry_points={
        'console_scripts': [
            'fetch_data=src.scripts.fetch_data:main',
            'train_agent=src.training:main',
            'run_simulation=src.scripts.run_simulation:main'
        ]
    },
    include_package_data=True,
    zip_safe=False
)

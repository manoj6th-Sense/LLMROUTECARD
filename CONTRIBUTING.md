# Contributing to Scorecard Router

Thank you for your interest in contributing to **Scorecard Router**!

We welcome contributions from the community, including:
- New model adapters and pricing configurations
- Extended vertical weight profiles (e.g., Legal, CyberSecurity, Retail)
- Integration adapters for orchestration frameworks (LangGraph, CrewAI, AutoGen, Semantic Kernel)
- Real-time token-burn estimators and drift-detection algorithms

---

## 🛠️ Development Setup

1. **Clone the repository**:
   ```bash
   git clone https://github.com/manojnayak/scorecard-router.git
   cd scorecard-router
   ```

2. **Create a virtual environment**:
   ```bash
   python -m venv .venv
   source .venv/bin/activate  # On Windows: .venv\Scripts\activate
   ```

3. **Install in editable mode with development dependencies**:
   ```bash
   pip install -e ".[dev]"
   ```

4. **Run tests**:
   ```bash
   pytest tests/
   ```

---

## 📋 Pull Request Guidelines

1. Ensure all unit tests pass (`pytest tests/`).
2. Follow PEP 8 style guidelines (`black` and `flake8`).
3. If adding a new feature or mathematical criterion, include accompanying tests and documentation.
4. Keep commit messages clear and descriptive.

---

## 📄 License
By contributing, you agree that your contributions will be licensed under the project's [MIT License](LICENSE).

# Contributing to DataAgent

Thank you for your interest in contributing to DataAgent! This document provides guidelines and information for contributors.

## 🤝 How to Contribute

### Reporting Issues
- Use GitHub Issues to report bugs or request features
- Provide detailed descriptions and steps to reproduce
- Include system information (OS, Python version, etc.)

### Development Process
1. Fork the repository
2. Create a feature branch: `git checkout -b feature/your-feature-name`
3. Make your changes
4. Add tests if applicable
5. Update documentation
6. Submit a pull request

### Code Style
- Follow PEP 8 Python style guidelines
- Use meaningful variable and function names
- Add docstrings to all functions and classes
- Keep functions focused and modular

### Testing
- Add unit tests for new functionality
- Ensure all existing tests pass
- Test with different data types and edge cases

## 📋 Development Setup

1. **Clone your fork:**
   ```bash
   git clone https://github.com/yourusername/dataagent.git
   cd dataagent
   ```

2. **Create development environment:**
   ```bash
   python -m venv dev-env
   source dev-env/bin/activate  # Linux/Mac
   # or
   dev-env\Scripts\activate     # Windows
   ```

3. **Install development dependencies:**
   ```bash
   pip install -r requirements.txt
   pip install -r requirements-dev.txt  # If exists
   ```

4. **Run tests:**
   ```bash
   python -m pytest tests/
   ```

## 🎯 Contribution Areas

### High Priority
- Performance optimizations
- Additional file format support (Excel, JSON)
- Enhanced error handling
- Memory usage improvements

### Medium Priority  
- New visualization types
- Additional feature engineering strategies
- Better quality assessment rules
- UI/UX improvements

### Low Priority
- Documentation improvements
- Code refactoring
- Additional tests
- Example datasets

## 📝 Pull Request Guidelines

### Before Submitting
- [ ] Code follows project style guidelines
- [ ] Tests pass locally
- [ ] Documentation is updated
- [ ] Commit messages are clear and descriptive

### PR Description Template
```markdown
## Description
Brief description of changes

## Type of Change
- [ ] Bug fix
- [ ] New feature  
- [ ] Breaking change
- [ ] Documentation update

## Testing
- [ ] Unit tests added/updated
- [ ] Manual testing completed
- [ ] Edge cases considered

## Screenshots/Examples
If applicable, add screenshots or examples
```

## 🐛 Bug Reports

Use this template for bug reports:

```markdown
**Describe the bug**
A clear description of what the bug is.

**To Reproduce**
Steps to reproduce the behavior:
1. Go to '...'
2. Click on '....'
3. See error

**Expected behavior**
What you expected to happen.

**Screenshots**
If applicable, add screenshots.

**Environment:**
- OS: [e.g. Windows 10]
- Python version: [e.g. 3.9.7]
- DataAgent version: [e.g. 1.0.0]

**Additional context**
Any other context about the problem.
```

## 💡 Feature Requests

Use this template for feature requests:

```markdown
**Is your feature request related to a problem?**
A clear description of what the problem is.

**Describe the solution you'd like**
A clear description of what you want to happen.

**Describe alternatives you've considered**
Other solutions you've considered.

**Additional context**
Any other context or screenshots.
```

## 📚 Code of Conduct

- Be respectful and inclusive
- Focus on what is best for the community
- Show empathy towards other community members
- Accept constructive criticism gracefully

## 🏷️ Versioning

We use [Semantic Versioning](http://semver.org/):
- Major version for incompatible API changes
- Minor version for backwards-compatible functionality
- Patch version for backwards-compatible bug fixes

## 📄 License

By contributing to DataAgent, you agree that your contributions will be licensed under the MIT License.

# 🤖 DataAgent - Intelligent Data Analysis Platform

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![Streamlit](https://img.shields.io/badge/Built%20with-Streamlit-red.svg)](https://streamlit.io/)
[![MIT License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

**DataAgent** is an intelligent, multi-agent data analysis platform that automates the entire data science workflow. Upload a CSV file and get comprehensive analysis, visualizations, and AI-powered insights in minutes - no coding required!

![DataAgent Demo](docs/demo.gif)

## ✨ Features

### 🎯 **One-Click Analysis**
- Upload CSV → Get comprehensive analysis automatically
- No coding or data science expertise required
- Complete workflow in 2-5 minutes

### 🤖 **Multi-Agent Architecture**
- **ManagerAgent**: Orchestrates the entire workflow
- **CleanerAgent**: Handles missing data, outliers, and feature engineering
- **AnalyserAgent**: Statistical analysis and intelligent quality scoring
- **PlotAgent**: Automated visualization generation
- **LLMReportAgent**: AI-powered insights using local Mistral LLM

### 🔍 **Intelligent Data Quality Assessment**
- Context-aware quality scoring (realistic 55-75% scores, not inflated 95%+)
- Distinguishes between original and engineered features
- Actionable recommendations for data improvement
- Comprehensive quality alerts and warnings

### 🛠️ **Advanced Feature Engineering**
- 10+ automatic feature creation strategies
- Statistical combinations (ratios, differences, products)
- Intelligent binning (quantile-based, equal-width)
- Mathematical transformations (squares, logs, square roots)
- One-hot encoding for categorical variables

### 📊 **Automated Visualizations**
- Distribution plots for all numeric columns
- Correlation heatmaps
- Missing data patterns
- Outlier detection plots
- Statistical summaries

### 🔒 **Privacy-First Design**
- All processing happens locally
- No data sent to external APIs
- Local Mistral LLM for AI insights
- Complete data privacy and security

## 🚀 Quick Start

### Prerequisites

- Python 3.8 or higher
- 4GB+ RAM recommended
- [Ollama](https://ollama.ai/) installed for LLM functionality

### Installation

1. **Clone the repository:**
   ```bash
   git clone https://github.com/yourusername/dataagent.git
   cd dataagent
   ```

2. **Create virtual environment:**
   ```bash
   python -m venv venv
   
   # Windows
   venv\Scripts\activate
   
   # Linux/Mac
   source venv/bin/activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Install and setup Ollama (for AI insights):**
   ```bash
   # Install Ollama from https://ollama.ai/
   
   # Pull the Mistral model
   ollama pull mistral
   ```

5. **Run the application:**
   ```bash
   streamlit run app.py
   ```

6. **Open your browser:**
   Navigate to `http://localhost:8501`

## 📖 Usage

### Basic Workflow

1. **Upload Data**: Drag and drop your CSV file or use the file browser
2. **Watch Processing**: Real-time progress as each agent processes your data
3. **Review Results**: 
   - Data overview and quality metrics
   - Automated visualizations
   - Feature engineering results
   - AI-generated insights and recommendations
4. **Download Reports**: Get human-readable analysis reports

### Example Output

For a typical dataset, DataAgent will:
- ✅ Clean and validate 18 rows, 7 original columns
- ✅ Engineer 10+ new features (ratios, binning, transformations)
- ✅ Generate quality score (e.g., 55/100 - realistic assessment)
- ✅ Create 15+ automated visualizations
- ✅ Produce AI-powered executive summary and recommendations
- ⏱️ Complete analysis in 2-5 minutes

## 🏗️ Architecture

### System Overview
```
Raw Data → ManagerAgent → CleanerAgent → AnalyserAgent → PlotAgent → LLMReportAgent → Results
```

### Agent Responsibilities

| Agent | Purpose | Key Features |
|-------|---------|--------------|
| **ManagerAgent** | Workflow orchestration | Progress tracking, result aggregation |
| **CleanerAgent** | Data preprocessing | Missing data handling, outlier detection, feature engineering |
| **AnalyserAgent** | Statistical analysis | Quality scoring, column type detection, statistical summaries |
| **PlotAgent** | Visualization | Automated chart generation, distribution analysis |
| **LLMReportAgent** | AI insights | Natural language insights, recommendations |

### Data Quality Engine

The heart of DataAgent is its intelligent data quality assessment:

- **Context-Aware Scoring**: Understands the difference between original data and engineered features
- **Realistic Assessments**: Provides actionable scores (55-75%) instead of meaningless high scores
- **Smart Thresholds**: Different quality criteria for different column types
- **Actionable Recommendations**: Specific steps to improve data quality

## 📁 Project Structure

```
DataAgent/
├── app.py                          # Main Streamlit application
├── requirements.txt                # Python dependencies
├── README.md                       # This file
├── .gitignore                     # Git ignore rules
├── agents/                        # Agent implementations
│   ├── __init__.py
│   ├── manager.py                 # Workflow orchestration
│   ├── cleaner.py                 # Data cleaning and feature engineering
│   ├── analyser.py                # Statistical analysis
│   ├── plotter.py                 # Visualization generation
│   └── llm_reporter.py            # AI report generation
├── utils/                         # Utility modules
│   ├── __init__.py
│   ├── data_quality_engine.py     # Intelligent quality assessment
│   ├── column_analyzer.py         # Column type detection
│   ├── feature_engineer.py        # Feature engineering strategies
│   └── data_io.py                 # Data input/output handling
├── prompts/                       # LLM prompt templates
├── outputs/                       # Generated analysis results
├── test_outputs/                  # Test results
└── docs/                          # Documentation
```

## 🧪 Technical Highlights

### Feature Engineering Capabilities
- **Statistical Features**: Ratios, differences, products, correlations
- **Binning Strategies**: Quantile-based, equal-width, custom thresholds
- **Mathematical Transforms**: Squares, cubes, logarithms, square roots
- **Categorical Encoding**: One-hot encoding, label encoding
- **Interaction Features**: Cross-column combinations

### Quality Assessment Innovation
```python
# Example: Context-aware quality scoring
base_score = 100
# Heavy penalties for original data issues
deductions += original_critical * 15
deductions += original_warnings * 5
# Light penalties for engineered feature issues (expected)
deductions += engineered_critical * 3
deductions += engineered_warnings * 1
```

### Privacy & Security
- **Local Processing**: All analysis happens on your machine
- **No External APIs**: Data never leaves your environment
- **Local LLM**: Mistral model runs locally via Ollama
- **Secure Cleanup**: Temporary files properly managed

## 🔧 Configuration

### Quality Thresholds (Customizable)
```python
thresholds = {
    'missing_pct_critical': 0.5,    # >50% missing data
    'missing_pct_warning': 0.2,     # >20% missing data
    'skewness_critical': 2.0,       # |skewness| > 2
    'outlier_pct_critical': 0.1,    # >10% outliers
    # ... more thresholds
}
```

### LLM Configuration
- Model: Mistral (default)
- Timeout: 300 seconds
- Context window: 4096 tokens
- Temperature: 0.7

## 📊 Performance Metrics

- **Processing Speed**: 2-5 minutes for typical datasets (1K-10K rows)
- **Memory Usage**: ~2-4GB for large datasets
- **Feature Engineering**: 10+ new features per dataset
- **Visualization**: 15+ automated charts
- **Quality Assessment**: Realistic 55-75% scores

## 🤝 Contributing

We welcome contributions! Please see our [Contributing Guidelines](CONTRIBUTING.md) for details.

### Development Setup
1. Fork the repository
2. Create a feature branch: `git checkout -b feature-name`
3. Make your changes and add tests
4. Run tests: `python -m pytest`
5. Submit a pull request

### Contribution Areas
- New feature engineering strategies
- Additional visualization types
- Enhanced quality assessment rules
- Performance optimizations
- Documentation improvements

## 📋 Requirements

### System Requirements
- **OS**: Windows 10+, macOS 10.15+, or Linux
- **RAM**: 4GB minimum, 8GB recommended
- **Storage**: 2GB free space
- **Python**: 3.8 or higher

### Dependencies
See `requirements.txt` for complete list. Key dependencies:
- `streamlit >= 1.28.0`
- `pandas >= 1.5.0`
- `numpy >= 1.21.0`
- `matplotlib >= 3.5.0`
- `seaborn >= 0.11.0`
- `scikit-learn >= 1.1.0`
- `requests >= 2.28.0`

## 🔍 Troubleshooting

### Common Issues

**1. Ollama not found**
```bash
# Install Ollama from https://ollama.ai/
# Then pull the model:
ollama pull mistral
```

**2. Memory errors with large datasets**
- Reduce dataset size or increase system RAM
- Use data sampling for initial analysis

**3. Slow LLM generation**
- Ensure Ollama is running: `ollama serve`
- Check system resources and close other applications

**4. Streamlit port conflicts**
```bash
# Use a different port:
streamlit run app.py --server.port 8502
```

### Getting Help
- 📖 Check the [Documentation](docs/)
- 🐛 Report bugs via [GitHub Issues](https://github.com/yourusername/dataagent/issues)
- 💬 Ask questions in [Discussions](https://github.com/yourusername/dataagent/discussions)

## 📈 Roadmap

### Upcoming Features
- [ ] Support for Excel and JSON files
- [ ] Real-time data streaming analysis
- [ ] Custom model integration (GPT, Claude)
- [ ] Advanced statistical tests
- [ ] Interactive dashboard export
- [ ] API endpoint for programmatic access
- [ ] Docker containerization
- [ ] Cloud deployment options

### Long-term Vision
- Multi-format data support (databases, APIs, cloud storage)
- Advanced ML model recommendations
- Collaborative analysis workspace
- Enterprise security features

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- **Streamlit** for the amazing web framework
- **Ollama** for local LLM capabilities
- **Pandas & NumPy** for data processing excellence
- **Matplotlib & Seaborn** for visualization power
- **Open source community** for inspiration and tools

## 📞 Contact

- **Author**: Your Name
- **Email**: your.email@example.com
- **LinkedIn**: [Your LinkedIn](https://linkedin.com/in/yourprofile)
- **GitHub**: [@yourusername](https://github.com/yourusername)

---

**⭐ If DataAgent helps you, please star this repository!**

Made with ❤️ for the data science community

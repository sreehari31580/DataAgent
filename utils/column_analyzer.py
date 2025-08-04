"""
Column Analyzer - Intelligent column type detection and handling.
This module provides robust, general-purpose column analysis for any dataset.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional
import re
from datetime import datetime
import logging

logger = logging.getLogger(__name__)

class ColumnAnalyzer:
    """
    Intelligent column analyzer that detects column types and provides appropriate handling strategies.
    Designed to work with any dataset structure.
    """
    
    def __init__(self):
        # ID column patterns (case-insensitive)
        self.id_patterns = [
            r'^id$', r'_id$', r'^user_id$', r'^customer_id$', r'^employee_id$',
            r'^product_id$', r'^order_id$', r'^transaction_id$', r'^record_id$',
            r'^uuid$', r'^guid$', r'^key$', r'^primary_key$', r'^index$'
        ]
        
        # Date column patterns
        self.date_patterns = [
            r'date$', r'_date$', r'^date_', r'time$', r'_time$', r'^time_',
            r'created$', r'updated$', r'^created_', r'^updated_', r'hire_date',
            r'birth_date', r'start_date', r'end_date', r'expiry_date'
        ]
        
        # Text/comment column patterns
        self.text_patterns = [
            r'comment$', r'comments$', r'note$', r'notes$', r'description$',
            r'desc$', r'text$', r'message$', r'feedback$', r'review$',
            r'remark$', r'remark$', r'content$', r'body$', r'summary$'
        ]
        
        # Categorical column patterns
        self.categorical_patterns = [
            r'category$', r'type$', r'status$', r'state$', r'gender$',
            r'color$', r'brand$', r'model$', r'class$', r'group$',
            r'level$', r'grade$', r'rank$', r'class$', r'division$'
        ]
        
        # Numeric column patterns
        self.numeric_patterns = [
            r'amount$', r'price$', r'cost$', r'value$', r'score$',
            r'rate$', r'percentage$', r'percent$', r'count$', r'number$',
            r'quantity$', r'weight$', r'height$', r'width$', r'length$',
            r'age$', r'salary$', r'income$', r'revenue$', r'profit$'
        ]
        
        # Enhanced patterns for extended type inference
        
        # Boolean patterns
        self.boolean_patterns = [
            r'^is_', r'_flag$', r'_active$', r'_enabled$', r'_valid$',
            r'^has_', r'_exists$', r'_available$', r'_completed$',
            r'^can_', r'_allowed$', r'_permitted$', r'_approved$'
        ]
        
        # Currency patterns
        self.currency_patterns = [
            r'price$', r'cost$', r'amount$', r'value$', r'revenue$',
            r'income$', r'salary$', r'wage$', r'payment$', r'fee$',
            r'charge$', r'expense$', r'budget$', r'balance$', r'credit$',
            r'debit$', r'cash$', r'money$', r'currency$', r'usd$', r'eur$'
        ]
        
        # Geo-coordinate patterns
        self.geo_patterns = [
            r'lat$', r'latitude$', r'lon$', r'longitude$', r'coord$',
            r'location$', r'gps$', r'position$', r'address$', r'city$',
            r'state$', r'country$', r'zip$', r'postal$', r'region$'
        ]
        
        # JSON patterns
        self.json_patterns = [
            r'json$', r'data$', r'config$', r'settings$', r'params$',
            r'attributes$', r'metadata$', r'properties$', r'info$'
        ]
        
        # Column role patterns
        self.primary_key_patterns = [
            r'^id$', r'_id$', r'^primary_key$', r'^key$', r'^uuid$',
            r'^guid$', r'^index$', r'^pk$', r'^primary$'
        ]
        
        self.foreign_key_patterns = [
            r'_id$', r'_fk$', r'_ref$', r'_reference$', r'_link$',
            r'_rel$', r'_relation$', r'_parent$', r'_child$'
        ]
        
        self.target_patterns = [
            r'target$', r'label$', r'class$', r'category$', r'outcome$',
            r'result$', r'prediction$', r'response$', r'dependent$',
            r'y$', r'^target_', r'^label_', r'^class_'
        ]
    
    def analyze_columns(self, df: pd.DataFrame) -> Dict[str, Dict]:
        """
        Analyze all columns in the dataset and classify them appropriately.
        
        Args:
            df (pd.DataFrame): Input dataframe
            
        Returns:
            Dict containing column classifications and recommendations
        """
        # Handle empty DataFrame
        if df.empty:
            logger.warning("Empty DataFrame provided for column analysis")
            return {
                'id_columns': [],
                'date_columns': [],
                'text_columns': [],
                'categorical_columns': [],
                'numeric_columns': [],
                'boolean_columns': [],
                'unknown_columns': list(df.columns),  # All columns are unknown in empty DataFrame
                'recommendations': {},
                'summary': {
                    'total_columns': len(df.columns),
                    'empty_dataset': True,
                    'message': 'Empty dataset - no meaningful column analysis possible'
                }
            }
        
        analysis = {
            'id_columns': [],
            'date_columns': [],
            'text_columns': [],
            'categorical_columns': [],
            'numeric_columns': [],
            'boolean_columns': [],
            'currency_columns': [],
            'geo_columns': [],
            'json_columns': [],
            'primary_keys': [],
            'foreign_keys': [],
            'target_columns': [],
            'feature_columns': [],
            'unknown_columns': [],
            'recommendations': {}
        }
        
        for col in df.columns:
            col_lower = str(col).lower()
            dtype = df[col].dtype
            
            # Enhanced type inference (check before role identification)
            if self._is_currency_column(col_lower, df[col], dtype):
                analysis['currency_columns'].append(col)
                analysis['numeric_columns'].append(col)  # Also numeric
                analysis['feature_columns'].append(col)  # Also a feature
                analysis['recommendations'][col] = {
                    'action': 'analyze_monetary',
                    'reason': 'Currency data - monetary values',
                    'handling': 'Analyze with currency context, check for outliers'
                }
            
            elif self._is_geo_column(col_lower, df[col], dtype):
                analysis['geo_columns'].append(col)
                analysis['recommendations'][col] = {
                    'action': 'analyze_spatial',
                    'reason': 'Geographic data - location information',
                    'handling': 'Consider for spatial analysis, mapping'
                }
            
            elif self._is_json_column(col_lower, df[col], dtype):
                analysis['json_columns'].append(col)
                analysis['recommendations'][col] = {
                    'action': 'parse_json',
                    'reason': 'JSON data - structured information',
                    'handling': 'Parse and extract nested fields'
                }
            
            elif self._is_boolean_column(df[col], dtype):
                analysis['boolean_columns'].append(col)
                analysis['feature_columns'].append(col)  # Also a feature
                analysis['recommendations'][col] = {
                    'action': 'encode_boolean',
                    'reason': 'Boolean data - binary categorical',
                    'handling': 'Convert to 0/1 or keep as boolean for analysis'
                }
            
            # Enhanced column role identification (after type inference)
            elif self._is_primary_key(col_lower, df[col], dtype):
                analysis['primary_keys'].append(col)
                analysis['recommendations'][col] = {
                    'action': 'exclude_from_analysis',
                    'reason': 'Primary key - unique identifier',
                    'handling': 'Keep for reference, exclude from modeling'
                }
            
            elif self._is_foreign_key(col_lower, df[col], dtype):
                analysis['foreign_keys'].append(col)
                analysis['feature_columns'].append(col)  # Also a feature
                analysis['recommendations'][col] = {
                    'action': 'analyze_carefully',
                    'reason': 'Foreign key - reference to another table',
                    'handling': 'Consider for joins, analyze cardinality'
                }
            
            # Target column logic: allow numeric/target overlap
            elif self._is_target_column(col_lower, df[col], dtype):
                analysis['target_columns'].append(col)
                if pd.api.types.is_numeric_dtype(df[col]):
                    if col not in analysis['numeric_columns']:
                        analysis['numeric_columns'].append(col)
                analysis['recommendations'][col] = {
                    'action': 'preserve_for_modeling',
                    'reason': 'Target variable - dependent variable for ML',
                    'handling': 'Keep as target, analyze distribution'
                }
            
            # Check for ID columns
            elif self._is_id_column(col_lower, df[col], dtype):
                analysis['id_columns'].append(col)
                analysis['recommendations'][col] = {
                    'action': 'exclude_from_analysis',
                    'reason': 'Unique identifier - not suitable for statistical analysis',
                    'handling': 'Keep for reference, exclude from modeling/analysis'
                }
            
            # Check for categorical columns (before date/text)
            elif self._is_categorical_column(col_lower, df[col], dtype):
                analysis['categorical_columns'].append(col)
                analysis['feature_columns'].append(col)  # Also a feature
                analysis['recommendations'][col] = {
                    'action': 'encode_appropriately',
                    'reason': 'Categorical data - encode for analysis',
                    'handling': 'Use label encoding or one-hot encoding based on cardinality'
                }
            
            # Check for date columns (before text)
            elif self._is_date_column(col_lower, df[col], dtype):
                analysis['date_columns'].append(col)
                analysis['recommendations'][col] = {
                    'action': 'convert_to_features',
                    'reason': 'Date column - should be converted to meaningful features',
                    'handling': 'Extract year, month, day, or calculate time differences'
                }
            
            # Check for text columns
            elif self._is_text_column(col_lower, df[col], dtype):
                analysis['text_columns'].append(col)
                analysis['recommendations'][col] = {
                    'action': 'preserve_for_reporting',
                    'reason': 'Text data - preserve for LLM analysis and reporting',
                    'handling': 'Keep samples for reporting, optionally encode for ML'
                }
            
            # Check for numeric columns
            elif self._is_numeric_column(col_lower, df[col], dtype):
                analysis['numeric_columns'].append(col)
                analysis['feature_columns'].append(col)  # Also a feature
                analysis['recommendations'][col] = {
                    'action': 'analyze_statistically',
                    'reason': 'Numeric data - suitable for statistical analysis',
                    'handling': 'Include in correlation analysis, outlier detection, etc.'
                }
            
            # Unknown columns
            else:
                analysis['unknown_columns'].append(col)
                analysis['recommendations'][col] = {
                    'action': 'analyze_based_on_dtype',
                    'reason': 'Unknown column type - analyze based on data type',
                    'handling': 'Treat based on actual data type and content'
                }
        
        # Generate summary recommendations
        analysis['summary'] = self._generate_summary_recommendations(analysis)
        
        logger.info(f"Column analysis completed: {len(analysis['id_columns'])} IDs, "
                   f"{len(analysis['date_columns'])} dates, {len(analysis['text_columns'])} texts, "
                   f"{len(analysis['categorical_columns'])} categorical, {len(analysis['numeric_columns'])} numeric")
        
        return analysis
    
    def infer_domain(self, columns: List[str]) -> str:
        """
        Infer the domain of the dataset based on column names.
        Enhanced for universal compatibility with billions of datasets.
        
        Args:
            columns (List[str]): List of column names
            
        Returns:
            str: Inferred domain ('hr', 'sales', 'healthcare', 'finance', 'iot', 'ecommerce', 'education', 'generic')
        """
        if not columns:
            return 'generic'
        
        # Normalize column names for better matching
        colset = set([c.lower().replace('_', ' ').replace('-', ' ') for c in columns])
        
        # HR/Employee Analytics
        hr_keywords = {
            'employee', 'staff', 'worker', 'personnel', 'team member', 'associate',
            'salary', 'wage', 'compensation', 'pay', 'income', 'earnings',
            'department', 'division', 'team', 'unit', 'group', 'section',
            'hire date', 'start date', 'joining date', 'employment date',
            'performance', 'rating', 'score', 'evaluation', 'review',
            'manager', 'supervisor', 'lead', 'boss', 'director',
            'position', 'role', 'job title', 'designation', 'function',
            'tenure', 'experience', 'years', 'duration', 'length of service',
            'age', 'birth date', 'demographics', 'gender', 'ethnicity',
            'promotion', 'advancement', 'career', 'level', 'grade'
        }
        
        # Sales & Marketing
        sales_keywords = {
            'sales', 'revenue', 'income', 'profit', 'margin', 'earnings',
            'deal', 'opportunity', 'prospect', 'territory', 'region',
            'quarter', 'month', 'period', 'fiscal', 'financial year',
            'commission', 'target', 'quota', 'performance', 'achievement'
        }
        
        # E-commerce
        ecommerce_keywords = {
            'cart', 'basket', 'shopping', 'checkout', 'purchase',
            'product', 'item', 'sku', 'asin', 'upc', 'ean',
            'category', 'brand', 'manufacturer', 'vendor', 'seller',
            'rating', 'review', 'feedback', 'comment', 'sentiment',
            'shipping', 'delivery', 'tracking', 'fulfillment', 'logistics',
            'discount', 'coupon', 'promotion', 'offer', 'deal',
            'return', 'refund', 'exchange', 'warranty', 'guarantee',
            'order', 'customer', 'price', 'quantity'  # Add these to distinguish from sales
        }
        
        # Healthcare
        healthcare_keywords = {
            'patient', 'medical', 'health', 'clinical', 'treatment',
            'diagnosis', 'condition', 'disease', 'illness', 'symptom',
            'doctor', 'physician', 'nurse', 'practitioner', 'specialist',
            'hospital', 'clinic', 'facility', 'center', 'ward',
            'medication', 'drug', 'prescription', 'dosage', 'therapy',
            'visit', 'appointment', 'consultation', 'examination',
            'lab', 'test', 'result', 'vital', 'measurement',
            'insurance', 'coverage', 'claim', 'billing', 'payment'
        }
        
        # Finance & Banking
        finance_keywords = {
            'transaction', 'payment', 'transfer', 'deposit', 'withdrawal',
            'account', 'balance', 'amount', 'money', 'currency',
            'bank', 'financial', 'credit', 'debit', 'loan',
            'interest', 'rate', 'apr', 'fee', 'charge',
            'investment', 'portfolio', 'stock', 'bond', 'fund',
            'budget', 'expense', 'income', 'revenue', 'profit',
            'risk', 'compliance', 'audit', 'report', 'statement'
        }
        
        # IoT & Sensor Data
        iot_keywords = {
            'sensor', 'device', 'equipment', 'machine', 'hardware',
            'timestamp', 'time', 'date', 'reading', 'measurement',
            'location', 'gps', 'coordinates', 'latitude', 'longitude',
            'status', 'state', 'condition', 'health', 'performance',
            'temperature', 'humidity', 'pressure', 'voltage', 'current',
            'signal', 'data', 'metric', 'parameter', 'value',
            'alert', 'alarm', 'warning', 'threshold', 'limit'
        }
        
        # Education
        education_keywords = {
            'student', 'pupil', 'learner', 'enrollment', 'registration',
            'course', 'class', 'subject', 'module', 'curriculum',
            'grade', 'score', 'mark', 'assessment', 'exam',
            'teacher', 'instructor', 'professor', 'faculty', 'staff',
            'school', 'university', 'college', 'institution', 'campus',
            'attendance', 'participation', 'engagement', 'performance',
            'graduation', 'degree', 'certificate', 'diploma', 'qualification'
        }
        
        # Calculate match scores for each domain
        domain_scores = {
            'hr': sum(1 for col in colset for keyword in hr_keywords if keyword in col),
            'sales': sum(1 for col in colset for keyword in sales_keywords if keyword in col),
            'ecommerce': sum(1 for col in colset for keyword in ecommerce_keywords if keyword in col),
            'healthcare': sum(1 for col in colset for keyword in healthcare_keywords if keyword in col),
            'finance': sum(1 for col in colset for keyword in finance_keywords if keyword in col),
            'iot': sum(1 for col in colset for keyword in iot_keywords if keyword in col),
            'education': sum(1 for col in colset for keyword in education_keywords if keyword in col)
        }
        
        # Find the domain with the highest score
        max_score = max(domain_scores.values())
        
        # Only return a specific domain if we have a clear match (score >= 2)
        if max_score >= 2:
            for domain, score in domain_scores.items():
                if score == max_score:
                    return domain
        
        # Fallback to generic if no clear domain match
        return 'generic'
    
    def _is_id_column(self, col_name: str, col_data: pd.Series, dtype) -> bool:
        """Check if column is an ID column."""
        # Check name patterns
        for pattern in self.id_patterns:
            if re.search(pattern, col_name):
                return True
        
        # Check data characteristics
        if dtype in ['object', 'string']:
            # Check if it looks like an ID (mostly unique, alphanumeric)
            if len(col_data) > 0:  # Prevent division by zero
                unique_ratio = col_data.nunique() / len(col_data)
                if unique_ratio > 0.9:  # Mostly unique
                    # Additional check: make sure it's not a date or text column
                    if not self._is_date_column(col_name, col_data, dtype) and not self._is_text_column(col_name, col_data, dtype):
                        return True
        
        return False
    
    def _is_date_column(self, col_name: str, col_data: pd.Series, dtype) -> bool:
        """Check if column contains date/time data."""
        # Check name patterns first (more specific)
        for pattern in self.date_patterns:
            if re.search(pattern, col_name):
                return True
        
        # Check data characteristics for date-like content
        if dtype == 'object' and len(col_data) > 0:
            sample_values = col_data.dropna().head(10)
            if len(sample_values) > 0:
                # Try to parse as datetime
                try:
                    parsed_dates = pd.to_datetime(sample_values, errors='coerce')
                    valid_dates = parsed_dates.notna().sum()
                    if valid_dates / len(sample_values) > 0.7:
                        return True
                except:
                    pass
                # Check for common date formats in strings
                date_formats = [
                    r'\d{4}-\d{2}-\d{2}',  # YYYY-MM-DD
                    r'\d{2}/\d{2}/\d{4}',  # MM/DD/YYYY
                    r'\d{2}-\d{2}-\d{4}',  # MM-DD-YYYY
                    r'\d{4}/\d{2}/\d{2}',  # YYYY/MM/DD
                ]
                date_count = 0
                for value in sample_values:
                    str_value = str(value)
                    if any(re.search(pattern, str_value) for pattern in date_formats):
                        date_count += 1
                if date_count / len(sample_values) > 0.7:
                    return True
        return False
    
    def _is_text_column(self, col_name: str, col_data: pd.Series, dtype) -> bool:
        """Check if column contains text data."""
        # Check name patterns first
        for pattern in self.text_patterns:
            if re.search(pattern, col_name):
                return True
        
        # Check data characteristics
        if dtype == 'object' and len(col_data) > 0:
            unique_ratio = col_data.nunique() / len(col_data)
            sample_values = col_data.dropna().head(10)
            if len(sample_values) > 0:
                avg_words = sum(len(str(val).split()) for val in sample_values) / len(sample_values)
                text_keywords = ['comment', 'note', 'description', 'text', 'message', 'feedback', 'review']
                if avg_words > 1.5 or unique_ratio > 0.5 or any(keyword in col_name.lower() for keyword in text_keywords):
                    return True
        return False
    
    def _is_categorical_column(self, col_name: str, col_data: pd.Series, dtype) -> bool:
        """Check if column contains categorical data."""
        # Check name patterns first
        for pattern in self.categorical_patterns:
            if re.search(pattern, col_name):
                return True
        
        # Check data characteristics
        if dtype == 'object' and len(col_data) > 0:
            unique_ratio = col_data.nunique() / len(col_data)
            sample_values = col_data.dropna().head(10)
            avg_words = sum(len(str(val).split()) for val in sample_values) / len(sample_values) if len(sample_values) > 0 else 0
            if unique_ratio < 0.3 and avg_words <= 1.5 and col_data.nunique() < 50:
                return True
        return False
    
    def _is_numeric_column(self, col_name: str, col_data: pd.Series, dtype) -> bool:
        """Check if column contains numeric data."""
        # Check name patterns first
        for pattern in self.numeric_patterns:
            if re.search(pattern, col_name):
                return True
        
        # Check data characteristics
        if pd.api.types.is_numeric_dtype(col_data):
            # Numeric columns should have reasonable cardinality
            if len(col_data) > 0:
                unique_ratio = col_data.nunique() / len(col_data)
                
                # Numeric columns typically have:
                # 1. Reasonable cardinality (not too sparse, not too dense)
                # 2. Values in reasonable ranges
                if 0.1 < unique_ratio < 0.95:  # Not too sparse, not too dense
                    sample_values = col_data.dropna().head(20)
                    if len(sample_values) > 0:
                        # Check if values are in reasonable numeric ranges
                        # (not just 0/1 or very small integers)
                        if not all(v in [0, 1] for v in sample_values):  # Not just binary
                            if not all(isinstance(v, (int, float)) and v == int(v) and 0 <= v <= 5 for v in sample_values):  # Not just small integers
                                return True
        
        return False
    
    def _is_boolean_column(self, col_data: pd.Series, dtype) -> bool:
        """Check if column is boolean."""
        if dtype == 'bool':
            return True
        
        # Check if it contains boolean-like values
        if dtype == 'object':
            unique_values = col_data.dropna().unique()
            if len(unique_values) <= 4:  # Small number of unique values
                # Check if they look like booleans
                bool_like = ['true', 'false', 'yes', 'no', '1', '0', 't', 'f', 'y', 'n', 'on', 'off']
                if all(str(v).lower() in bool_like for v in unique_values):
                    return True
        
        # Check for numeric boolean (0/1)
        elif pd.api.types.is_numeric_dtype(col_data):
            unique_values = col_data.dropna().unique()
            if len(unique_values) <= 3:  # Only 0, 1, and maybe NaN
                if all(v in [0, 1] for v in unique_values if pd.notna(v)):
                    return True
        
        return False
    
    def _is_currency_column(self, col_name: str, col_data: pd.Series, dtype) -> bool:
        """Check if column contains currency/monetary data."""
        # Check name patterns first
        for pattern in self.currency_patterns:
            if re.search(pattern, col_name):
                return True
        
        # Check data characteristics for currency symbols
        if dtype == 'object':
            sample_values = col_data.dropna().head(20)
            if len(sample_values) > 0:
                # Check for currency symbols
                currency_symbols = ['$', '€', '£', '¥', '₹', '₽', '₩', '₪']
                sample_str = sample_values.astype(str).str.cat(sep=' ')
                if any(symbol in sample_str for symbol in currency_symbols):
                    return True
                
                # Check for currency codes
                currency_codes = ['USD', 'EUR', 'GBP', 'JPY', 'INR', 'RUB', 'KRW', 'ILS']
                if any(code in sample_str.upper() for code in currency_codes):
                    return True
        
        # Check if numeric column has currency-like values
        elif pd.api.types.is_numeric_dtype(col_data):
            sample_values = col_data.dropna().head(20)
            if len(sample_values) > 0:
                # Check if values are in typical currency ranges
                if all(0 < v < 1000000 for v in sample_values):  # Reasonable currency range
                    # Check if column name suggests currency
                    currency_keywords = ['price', 'cost', 'amount', 'value', 'revenue', 'income', 'salary', 'wage']
                    if any(keyword in col_name.lower() for keyword in currency_keywords):
                        return True
        
        return False
    
    def _is_geo_column(self, col_name: str, col_data: pd.Series, dtype) -> bool:
        """Check if column contains geographic data."""
        # Check name patterns
        for pattern in self.geo_patterns:
            if re.search(pattern, col_name):
                return True
        
        # Check data characteristics for coordinates
        if dtype in ['float64', 'float32']:
            sample_values = col_data.dropna().head(20)
            if len(sample_values) > 0:
                # Check if values look like coordinates
                # Latitude: -90 to 90, Longitude: -180 to 180
                if col_name.lower() in ['lat', 'latitude']:
                    if all(-90 <= v <= 90 for v in sample_values):
                        return True
                elif col_name.lower() in ['lon', 'longitude']:
                    if all(-180 <= v <= 180 for v in sample_values):
                        return True
        
        return False
    
    def _is_json_column(self, col_name: str, col_data: pd.Series, dtype) -> bool:
        """Check if column contains JSON data."""
        # Check name patterns
        for pattern in self.json_patterns:
            if re.search(pattern, col_name):
                return True
        
        # Check data characteristics for JSON structure
        if dtype == 'object':
            sample_values = col_data.dropna().head(10)
            if len(sample_values) > 0:
                json_count = 0
                for value in sample_values:
                    str_value = str(value)
                    # Check for JSON-like structure
                    if (str_value.startswith('{') and str_value.endswith('}')) or \
                       (str_value.startswith('[') and str_value.endswith(']')):
                        json_count += 1
                
                # If more than 50% look like JSON
                if json_count / len(sample_values) > 0.5:
                    return True
        
        return False
    
    def _is_foreign_key(self, col_name: str, col_data: pd.Series, dtype) -> bool:
        """Check if column is a foreign key."""
        # Check name patterns first
        for pattern in self.foreign_key_patterns:
            if re.search(pattern, col_name):
                # Additional validation for foreign key characteristics
                if len(col_data) > 0:
                    # Foreign keys should have reasonable cardinality but not be unique
                    unique_ratio = col_data.nunique() / len(col_data)
                    if 0.1 < unique_ratio < 0.9:  # Between 10% and 90% unique
                        return True
        
        return False
    
    def _is_primary_key(self, col_name: str, col_data: pd.Series, dtype) -> bool:
        """Check if column is a primary key."""
        # Check name patterns first (more specific)
        for pattern in self.primary_key_patterns:
            if re.search(pattern, col_name):
                # Additional validation for primary key characteristics
                if len(col_data) > 0:
                    # Primary keys should be unique
                    if col_data.nunique() == len(col_data):
                        # And should not have too many nulls
                        null_ratio = col_data.isnull().sum() / len(col_data)
                        if null_ratio < 0.1:  # Less than 10% nulls
                            return True
        
        # Also check for unique columns with ID-like names even without pattern match
        if len(col_data) > 0:
            if col_data.nunique() == len(col_data):  # Unique
                null_ratio = col_data.isnull().sum() / len(col_data)
                if null_ratio < 0.1:  # Low nulls
                    # Check if name suggests ID
                    if any(id_word in col_name.lower() for id_word in ['id', 'key', 'uuid', 'guid']):
                        return True
        
        return False
    
    def _is_target_column(self, col_name: str, col_data: pd.Series, dtype) -> bool:
        """Check if column is a target variable for ML."""
        # Check name patterns first (more specific)
        for pattern in self.target_patterns:
            if re.search(pattern, col_name):
                return True
        
        # Check data characteristics - be more restrictive
        if len(col_data) > 0:
            # Target variables should have reasonable cardinality but not too many unique values
            unique_ratio = col_data.nunique() / len(col_data)
            
            # Only classify as target if:
            # 1. Has reasonable cardinality (not too sparse)
            # 2. Not too many unique values (not continuous)
            # 3. Name suggests it could be a target
            if 0.1 < unique_ratio < 0.5:  # More restrictive range
                # Check if column name suggests it could be a target
                target_keywords = ['target', 'label', 'class', 'outcome', 'result', 'prediction', 'score', 'rating']
                if any(keyword in col_name.lower() for keyword in target_keywords):
                    return True
                
                # For numeric columns, check if they look like scores/ratings
                if pd.api.types.is_numeric_dtype(col_data):
                    sample_values = col_data.dropna().head(10)
                    if len(sample_values) > 0:
                        # Check if values are in typical score ranges
                        if all(0 <= v <= 10 for v in sample_values):  # Likely a score
                            return True
        
        return False
    
    def _generate_summary_recommendations(self, analysis: Dict) -> Dict:
        """Generate summary recommendations based on column analysis."""
        summary = {
            'total_columns': sum(len(analysis[key]) for key in ['id_columns', 'date_columns', 'text_columns', 
                                                               'categorical_columns', 'numeric_columns', 'boolean_columns', 
                                                               'currency_columns', 'geo_columns', 'json_columns', 'unknown_columns']),
            'analysis_ready_columns': len(analysis['numeric_columns']) + len(analysis['categorical_columns']),
            'feature_engineering_needed': len(analysis['date_columns']) > 0,
            'text_processing_needed': len(analysis['text_columns']) > 0,
            'id_columns_present': len(analysis['id_columns']) > 0,
            'primary_keys_present': len(analysis['primary_keys']) > 0,
            'foreign_keys_present': len(analysis['foreign_keys']) > 0,
            'target_columns_present': len(analysis['target_columns']) > 0,
            'currency_columns_present': len(analysis['currency_columns']) > 0,
            'geo_columns_present': len(analysis['geo_columns']) > 0,
            'json_columns_present': len(analysis['json_columns']) > 0,
            'recommendations': []
        }
        
        # Generate specific recommendations
        if analysis['primary_keys']:
            summary['recommendations'].append(
                f"Found {len(analysis['primary_keys'])} primary key(s): {', '.join(analysis['primary_keys'])}"
            )
        
        if analysis['foreign_keys']:
            summary['recommendations'].append(
                f"Found {len(analysis['foreign_keys'])} foreign key(s): {', '.join(analysis['foreign_keys'])}"
            )
        
        if analysis['target_columns']:
            summary['recommendations'].append(
                f"Found {len(analysis['target_columns'])} target variable(s): {', '.join(analysis['target_columns'])}"
            )
        
        if analysis['currency_columns']:
            summary['recommendations'].append(
                f"Found {len(analysis['currency_columns'])} currency column(s): {', '.join(analysis['currency_columns'])}"
            )
        
        if analysis['geo_columns']:
            summary['recommendations'].append(
                f"Found {len(analysis['geo_columns'])} geographic column(s): {', '.join(analysis['geo_columns'])}"
            )
        
        if analysis['json_columns']:
            summary['recommendations'].append(
                f"Found {len(analysis['json_columns'])} JSON column(s): {', '.join(analysis['json_columns'])}"
            )
        
        if analysis['id_columns']:
            summary['recommendations'].append(
                f"Exclude {len(analysis['id_columns'])} ID column(s) from statistical analysis"
            )
        
        if analysis['date_columns']:
            summary['recommendations'].append(
                f"Convert {len(analysis['date_columns'])} date column(s) to meaningful features"
            )
        
        if analysis['text_columns']:
            summary['recommendations'].append(
                f"Process {len(analysis['text_columns'])} text column(s) for NLP analysis"
            )
        
        if analysis['boolean_columns']:
            summary['recommendations'].append(
                f"Encode {len(analysis['boolean_columns'])} boolean column(s) as 0/1"
            )
        
        if analysis['unknown_columns']:
            summary['recommendations'].append(
                f"Review {len(analysis['unknown_columns'])} unknown column(s) for appropriate handling"
            )
        
        return summary 
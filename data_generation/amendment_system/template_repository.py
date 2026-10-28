"""
Template Repository for loading and filtering amendment templates by properties.

Supports breakdown3_export.csv files.

COLUMN MAPPING BY FILE:
=======================

Common columns (all files):
    index, amendment_type, amendment_offer, amendment_offer_breakdown,
    amendment_type_value, target_item, target_field, target_field_value,
    new_item, new_item_size, template, unique

File-specific columns:
    +---------------------------------+----------+-------------+--------+-----+--------------+
    | File                            | original | is_compound | delete | add | size_pattern |
    +---------------------------------+----------+-------------+--------+-----+--------------+
    | add_new                         |          |             |        |     |              |
    | add_existing_same_size          |          |             |        |     |      ✓       |
    | add_existing_different_size     |          |             |        |     |              |
    | delete                          |    ✓     |             |        |     |              |
    | substitute                      |          |      ✓      |   ✓    |  ✓  |      ✓       |
    | modify_size                     |          |             |        |     |              |
    | modify_ingredients              |          |             |        |     |              |
    +---------------------------------+----------+-------------+--------+-----+--------------+

DIMENSION VALUES BY AMENDMENT TYPE:
===================================

amendment_offer_breakdown (all): explicitly_mentioned, not_mentioned, requires_inference
amendment_type_value (all): explicit, implicit

target_item:
    - add_new: explicit
    - add_existing_*: explicit, implicit__indirect, implicit__that
    - delete: explicit, implicit__indirect
    - substitute: explicit, implicit__that, implicit__indirect, implicit__not_mentioned
    - modify_size: explicit, implicit, implicit__that, implicit__indirect, implicit__not_mentioned
    - modify_ingredients: explicit, implicit__that, implicit__indirect, implicit__not_mentioned

target_field:
    - modify_size: explicit, implicit
    - modify_ingredients: implicit
    - all others: N/A

target_field_value:
    - modify_size: explicit, implicit__up, implicit__down
    - modify_ingredients: explicit
    - all others: N/A

new_item:
    - substitute: explicit
    - all others: N/A

new_item_size:
    - add_new: explicit
    - add_existing_same_size: explicit, implicit, depends
    - add_existing_different_size: explicit, implicit__up, implicit__down
    - substitute: explicit, implicit, depends
    - all others: N/A

substitute-specific:
    - size_pattern: flexible, new_implicit
    - is_compound: 0, 1
    - delete: explicit, implicit
    - add: explicit, implicit
"""
import csv
import random
from pathlib import Path
from typing import Dict, List, Optional, Any


class TemplateRepository:
    """Repository for managing and filtering amendment templates."""
    
    def __init__(self, templates_dir: str, file_suffix: str = "_breakdown3_export.csv"):
        """
        Load all template CSV files from the specified directory.
        
        Args:
            templates_dir: Path to directory containing template CSV files
            file_suffix: Suffix for template files (default: _breakdown3_export.csv)
        """
        self.templates_dir = Path(templates_dir)
        self.file_suffix = file_suffix
        self.templates = self._load_all_templates()
        
    def _load_all_templates(self) -> Dict[str, List[Dict[str, Any]]]:
        """Load all template CSV files."""
        templates = {}
        
        # Load each amendment type
        amendment_types = [
            'add_new',
            'add_existing_same_size',
            'add_existing_different_size',
            'delete',
            'substitute',
            'modify_size',
            'modify_ingredients'
        ]
        
        for amendment_type in amendment_types:
            csv_file = self.templates_dir / f"{amendment_type}{self.file_suffix}"
            if csv_file.exists():
                templates[amendment_type] = self._load_csv(csv_file, amendment_type)
            else:
                print(f"Warning: {csv_file} not found")
                
        return templates
    
    def _load_csv(self, csv_file: Path, amendment_type: str) -> List[Dict[str, Any]]:
        """Load a single CSV file."""
        templates = []
        with open(csv_file, 'r', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            for row in reader:
                # Ensure amendment_type is set (may already be in file)
                if 'amendment_type' not in row or not row['amendment_type']:
                    row['amendment_type'] = amendment_type
                
                # Convert boolean/flag columns
                bool_columns = ['is_well_formed', 'should_be_reused', 'looks_correct', 'unique', 'original', 'filter_ambiguous_alts', 'recency_heuristic']
                for bool_col in bool_columns:
                    if bool_col in row:
                        row[bool_col] = row[bool_col] in ('1', 'TRUE', 'True', 'true')
                
                # Handle is_compound (can be 0/1 or string)
                if 'is_compound' in row:
                    row['is_compound'] = row['is_compound'] in ('1', 'TRUE', 'True', 'true')
                
                templates.append(row)
        return templates
    
    def get_all_templates(self, amendment_type: Optional[str] = None) -> List[Dict[str, Any]]:
        """
        Get all templates, optionally filtered by amendment type.
        
        Args:
            amendment_type: Optional amendment type filter
            
        Returns:
            List of template dictionaries
        """
        if amendment_type:
            return self.templates.get(amendment_type, [])
        
        # Return all templates from all types
        all_templates = []
        for templates in self.templates.values():
            all_templates.extend(templates)
        return all_templates
    
    def filter_templates(
        self,
        amendment_type: Optional[str] = None,
        amendment_offer_breakdown: Optional[str] = None,
        amendment_type_value: Optional[str] = None,
        target_item: Optional[str] = None,
        target_field: Optional[str] = None,
        target_field_value: Optional[str] = None,
        new_item: Optional[str] = None,
        new_item_size: Optional[str] = None,
        size_pattern: Optional[str] = None,
        is_compound: Optional[bool] = None,
        delete_action: Optional[str] = None,
        add_action: Optional[str] = None,
        unique_only: Optional[bool] = True,
        original: Optional[bool] = None,
        # Legacy parameter names for backward compatibility
        amendment_offer_breakdown2: Optional[str] = None,
        amendment_type_breakdown2: Optional[str] = None,
        is_well_formed: Optional[bool] = None,  # Deprecated, ignored
        **kwargs
    ) -> List[Dict[str, Any]]:
        """
        Filter templates based on specified criteria.
        
        Args:
            amendment_type: Type of amendment (add_new, delete, etc.)
            amendment_offer_breakdown: explicitly_mentioned, not_mentioned, requires_inference
            amendment_type_value: explicit, implicit
            target_item: explicit, implicit__*, N/A
            target_field: explicit, implicit, N/A
            target_field_value: explicit, implicit__up, implicit__down, N/A
            new_item: explicit, N/A
            new_item_size: explicit, implicit, implicit__up, implicit__down, depends, N/A
            size_pattern: flexible, new_implicit (for substitute)
            is_compound: Whether template is compound (for substitute)
            delete_action: explicit, implicit (for substitute)
            add_action: explicit, implicit (for substitute)
            unique_only: Only return unique templates (default True)
            original: Filter by original flag (for delete templates)
            
        Returns:
            List of matching template dictionaries
        """
        templates = self.get_all_templates(amendment_type)
        
        # Handle legacy parameter names
        if amendment_offer_breakdown2 and not amendment_offer_breakdown:
            amendment_offer_breakdown = amendment_offer_breakdown2
        if amendment_type_breakdown2 and not amendment_type_value:
            amendment_type_value = amendment_type_breakdown2
        
        # Apply filters
        if amendment_offer_breakdown:
            templates = [t for t in templates if t.get('amendment_offer_breakdown') == amendment_offer_breakdown]
        
        if amendment_type_value:
            templates = [t for t in templates if t.get('amendment_type_value') == amendment_type_value]
        
        if target_item:
            templates = [t for t in templates if t.get('target_item') == target_item]
        
        if target_field:
            templates = [t for t in templates if t.get('target_field') == target_field]
        
        if target_field_value:
            templates = [t for t in templates if t.get('target_field_value') == target_field_value]
        
        if new_item:
            templates = [t for t in templates if t.get('new_item') == new_item]
        
        if new_item_size:
            templates = [t for t in templates if t.get('new_item_size') == new_item_size]
        
        if size_pattern:
            templates = [t for t in templates if t.get('size_pattern') == size_pattern]
        
        if is_compound is not None:
            templates = [t for t in templates if t.get('is_compound') == is_compound]
        
        if delete_action:
            templates = [t for t in templates if t.get('delete') == delete_action]
        
        if add_action:
            templates = [t for t in templates if t.get('add') == add_action]
        
        if unique_only:
            templates = [t for t in templates if t.get('unique', True)]
        
        if original is not None:
            templates = [t for t in templates if t.get('original') == original]
        
        return templates
    
    def sample_template(
        self,
        amendment_type: Optional[str] = None,
        amendment_offer_breakdown: Optional[str] = None,
        amendment_type_value: Optional[str] = None,
        target_item: Optional[str] = None,
        target_field: Optional[str] = None,
        target_field_value: Optional[str] = None,
        new_item: Optional[str] = None,
        new_item_size: Optional[str] = None,
        size_pattern: Optional[str] = None,
        is_compound: Optional[bool] = None,
        delete_action: Optional[str] = None,
        add_action: Optional[str] = None,
        unique_only: Optional[bool] = True,
        original: Optional[bool] = None,
        **kwargs
    ) -> Dict[str, Any]:
        """
        Sample a random template matching the specified criteria.
        
        Args:
            Same as filter_templates
            
        Returns:
            A randomly selected template dictionary
            
        Raises:
            ValueError: If no templates match the criteria
        """
        filtered = self.filter_templates(
            amendment_type=amendment_type,
            amendment_offer_breakdown=amendment_offer_breakdown,
            amendment_type_value=amendment_type_value,
            target_item=target_item,
            target_field=target_field,
            target_field_value=target_field_value,
            new_item=new_item,
            new_item_size=new_item_size,
            size_pattern=size_pattern,
            is_compound=is_compound,
            delete_action=delete_action,
            add_action=add_action,
            unique_only=unique_only,
            original=original,
            **kwargs
        )
        
        if not filtered:
            raise ValueError(
                f"No templates match criteria: "
                f"amendment_type={amendment_type}, "
                f"amendment_offer_breakdown={amendment_offer_breakdown}, "
                f"amendment_type_value={amendment_type_value}, "
                f"target_item={target_item}, "
                f"target_field_value={target_field_value}, "
                f"new_item_size={new_item_size}, "
                f"size_pattern={size_pattern}"
            )
        
        return random.choice(filtered)
    
    def get_distribution_stats(self, amendment_type: Optional[str] = None) -> Dict[str, Any]:
        """
        Get distribution statistics for template properties.
        
        Args:
            amendment_type: Optional amendment type to analyze
            
        Returns:
            Dictionary with counts for each property combination
        """
        templates = self.get_all_templates(amendment_type)
        
        dim_columns = [
            'amendment_offer_breakdown', 'amendment_type_value',
            'target_item', 'target_field', 'target_field_value',
            'new_item', 'new_item_size',
            'size_pattern', 'is_compound',
        ]
        optional_columns = ['delete', 'add']

        stats = {'total': len(templates)}
        for col in dim_columns + optional_columns:
            stats[f'by_{col}'] = {}

        for template in templates:
            for col in dim_columns:
                val = template.get(col, 'N/A')
                if val or val == 0 or val is False:
                    stats[f'by_{col}'][val] = stats[f'by_{col}'].get(val, 0) + 1

            for col in optional_columns:
                val = template.get(col)
                if val:
                    stats[f'by_{col}'][val] = stats[f'by_{col}'].get(val, 0) + 1

        return stats


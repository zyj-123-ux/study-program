#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Temporary cleanup script"""
import shutil
import os
from pathlib import Path

# Delete gui_application folder
if os.path.exists('gui_application'):
    shutil.rmtree('gui_application')
    print('✓ Deleted: gui_application/')

# Delete evaluation_results folder
if os.path.exists('evaluation_results'):
    shutil.rmtree('evaluation_results')
    print('✓ Deleted: evaluation_results/')

# Delete temp folder contents
temp_dir = Path('temp')
if temp_dir.exists():
    for item in temp_dir.iterdir():
        if item.is_file():
            item.unlink()
    print('✓ Cleaned: temp/')

# Delete old result images (keep recent ones)
results_dir = Path('results')
if results_dir.exists():
    result_files = sorted(results_dir.glob('*.jpg'))
    if len(result_files) > 5:
        for old_file in result_files[:-5]:
            old_file.unlink()
        print(f'✓ Cleaned old results (kept last 5)')

print('\n✅ Cleanup completed!')


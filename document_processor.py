#!/usr/bin/env python3
"""
Document processor for Google Drive files.
Supports PDFs, DOCX, Google Docs, and TXT files.
"""

import os
import re
import logging
from typing import List, Dict, Optional
from pathlib import Path

import fitz  # PyMuPDF
try:
    from googleapiclient.discovery import build
    from googleapiclient.http import MediaIoBaseDownload
    HAS_GOOGLE_API = True
except ImportError:
    build = None
    MediaIoBaseDownload = None
    HAS_GOOGLE_API = False
import io
from docx import Document as DocxDocument

# Spreadsheet support
try:
    import openpyxl
    HAS_OPENPYXL = True
except Exception:
    HAS_OPENPYXL = False

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class DocumentProcessor:
    def __init__(self, drive_service=None):
        self.drive_service = drive_service
    
    def extract_text_from_pdf(self, file_path: str) -> str:
        """Extract text from PDF files."""
        try:
            text = ""
            with fitz.open(file_path) as doc:
                for page in doc:
                    text += page.get_text()
            return text
        except Exception as e:
            logger.error(f"Error extracting PDF text: {e}")
            return ""
    
    def extract_text_from_docx(self, file_path: str) -> str:
        """Extract text from DOCX files."""
        try:
            doc = DocxDocument(file_path)
            text = ""
            for paragraph in doc.paragraphs:
                text += paragraph.text + "\n"
            return text
        except Exception as e:
            logger.error(f"Error extracting DOCX text: {e}")
            return ""
    
    def extract_text_from_google_doc(self, file_id: str) -> str:
        """Extract text from Google Docs via API."""
        try:
            if not self.drive_service:
                raise ValueError("Drive service not initialized")
            
            request = self.drive_service.files().export_media(
                fileId=file_id,
                mimeType='text/plain'
            )
            
            downloaded = io.BytesIO()
            downloader = MediaIoBaseDownload(downloaded, request)
            done = False
            
            while not done:
                status, done = downloader.next_chunk()
            
            return downloaded.getvalue().decode('utf-8')
        except Exception as e:
            logger.error(f"Error extracting Google Doc text: {e}")
            return ""

    def extract_text_from_txt(self, file_path: str) -> str:
        """Extract text from TXT files."""
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                return f.read()
        except Exception as e:
            logger.error(f"Error extracting TXT text: {e}")
            return ""

    def extract_text_from_xlsx(self, file_path: str) -> str:
        """Extract text from XLSX files with multiple searchable formats."""
        if not HAS_OPENPYXL:
            logger.error("openpyxl not installed. Run: pip install openpyxl")
            return ""
        try:
            wb = openpyxl.load_workbook(file_path, read_only=True, data_only=True)
            text_parts = []
            for sheet_name in wb.sheetnames:
                ws = wb[sheet_name]
                rows = list(ws.iter_rows(values_only=True))
                if not rows:
                    continue
                headers = [str(h).strip() if h is not None else f"col_{i}" for i, h in enumerate(rows[0])]
                text_parts.append(f"=== Sheet: {sheet_name} ===")
                # Find name and phone column indices
                name_idx = None
                phone_indices = []
                for i, h in enumerate(headers):
                    hl = h.lower()
                    if name_idx is None and ("name" in hl or "contact" in hl):
                        name_idx = i
                    if "phone" in hl:
                        phone_indices.append(i)
                # Format 1: Header: value rows (for semantic search)
                for row in rows[1:]:
                    row_vals = []
                    phone_vals = []
                    name_val = None
                    for i, v in enumerate(row):
                        if v is not None:
                            h = headers[i] if i < len(headers) else f"col_{i}"
                            row_vals.append(f"{h}: {v}")
                            if "phone" in h.lower() and str(v).strip():
                                phone_vals.append(str(v).strip())
                            if name_idx is not None and i == name_idx:
                                name_val = str(v).strip()
                    if row_vals:
                        text_parts.append(" | ".join(row_vals))
                    # Format 2a: Combined name + phone line (keeps them in same chunk)
                    if name_val and phone_vals:
                        for p in phone_vals:
                            text_parts.append(f"{name_val} phone number: {p}")
                    # Format 2b: Dedicated phone line with "phone number" keyword
                    for p in phone_vals:
                        text_parts.append(f"phone number: {p}")
                # Format 2c: Concatenated values per row (for fuzzy matching)
                for row in rows[1:]:
                    vals = [str(v).strip() for v in row if v is not None]
                    if vals:
                        text_parts.append(" ".join(vals))
            wb.close()
            return "\n".join(text_parts)
        except Exception as e:
            logger.error(f"Error extracting XLSX text: {e}")
            return ""

    def clean_text(self, text: str) -> str:
        """Clean extracted text."""
        # Remove excessive whitespace
        text = re.sub(r'\s+', ' ', text)
        # Remove special characters that might cause issues
        text = re.sub(r'[^\w\s\.\,\!\?\;\:\-\(\)\[\]\{\}\"\']', '', text)
        return text.strip()
    
    def process_file(self, file_info: Dict, download_dir: str = "downloads") -> Optional[Dict]:
        """Process a single file and return extracted text metadata."""
        try:
            file_id = file_info['id']
            file_name = file_info['name']
            mime_type = file_info.get('mimeType', '')
            
            logger.info(f"Processing file: {file_name}")
            
            # Create download directory if it doesn't exist
            os.makedirs(download_dir, exist_ok=True)
            
            # Determine file type and extraction method
            if mime_type == 'application/pdf':
                # Download PDF
                file_path = os.path.join(download_dir, file_name)
                self._download_file(file_id, file_path)
                text = self.extract_text_from_pdf(file_path)
                os.remove(file_path)  # Clean up
                
            elif mime_type == 'application/vnd.openxmlformats-officedocument.wordprocessingml.document':
                # Download DOCX
                file_path = os.path.join(download_dir, file_name)
                self._download_file(file_id, file_path)
                text = self.extract_text_from_docx(file_path)
                os.remove(file_path)  # Clean up

            elif mime_type == 'application/vnd.openxmlformats-officedocument.spreadsheetml.sheet':
                # Download XLSX
                file_path = os.path.join(download_dir, file_name)
                self._download_file(file_id, file_path)
                text = self.extract_text_from_xlsx(file_path)
                os.remove(file_path)  # Clean up
                
            elif mime_type == 'application/vnd.google-apps.document':
                # Google Doc - extract directly
                text = self.extract_text_from_google_doc(file_id)
                
            elif mime_type == 'text/plain':
                # Download TXT
                file_path = os.path.join(download_dir, file_name)
                self._download_file(file_id, file_path)
                text = self.extract_text_from_txt(file_path)
                os.remove(file_path)  # Clean up
                
            else:
                logger.warning(f"Unsupported file type: {mime_type}")
                return None
            
            # Clean and validate text
            text = self.clean_text(text)
            
            if not text or len(text.strip()) < 10:
                logger.warning(f"Empty or too short text extracted from {file_name}")
                return None
            
            return {
                'file_id': file_id,
                'file_name': file_name,
                'mime_type': mime_type,
                'text': text,
                'char_count': len(text),
                'word_count': len(text.split())
            }
            
        except Exception as e:
            logger.error(f"Error processing file {file_info.get('name', 'unknown')}: {e}")
            return None
    
    def _download_file(self, file_id: str, file_path: str):
        """Download a file from Google Drive."""
        if not self.drive_service:
            raise ValueError("Drive service not initialized")
        
        request = self.drive_service.files().get_media(fileId=file_id)
        downloaded = io.BytesIO()
        downloader = MediaIoBaseDownload(downloaded, request)
        done = False
        
        while not done:
            status, done = downloader.next_chunk()
        
        with open(file_path, 'wb') as f:
            f.write(downloaded.getvalue())
    
    def list_drive_files(self, folder_id: str = None, recursive: bool = True) -> List[Dict]:
        """List files in Google Drive folder, optionally recursing into subfolders."""
        if not self.drive_service:
            raise ValueError("Drive service not initialized")
        
        try:
            supported_types = [
                'application/pdf',
                'application/vnd.openxmlformats-officedocument.wordprocessingml.document',
                'application/vnd.google-apps.document',
                'text/plain'
            ]
            supported_folder_types = [
                'application/vnd.google-apps.folder'
            ]
            
            query = f"'{folder_id}' in parents" if folder_id else "'root' in parents"
            query += " and trashed = false"
            
            files = []
            page_token = None
            
            while True:
                results = self.drive_service.files().list(
                    q=query,
                    spaces='drive',
                    fields='nextPageToken, files(id, name, mimeType, modifiedTime, size)',
                    pageToken=page_token
                ).execute()
                
                items = results.get('files', [])
                
                for item in items:
                    mime = item.get('mimeType', '')
                    if mime in supported_types:
                        files.append(item)
                    elif recursive and mime in supported_folder_types:
                        # Recurse into subfolder
                        sub_files = self.list_drive_files(folder_id=item['id'], recursive=True)
                        files.extend(sub_files)
                
                page_token = results.get('nextPageToken')
                if not page_token:
                    break
            
            return files
            
        except Exception as e:
            logger.error(f"Error listing Drive files: {e}")
            return []
    
    def get_file_metadata(self, file_id: str) -> Dict:
        """Get metadata for a specific file."""
        if not self.drive_service:
            raise ValueError("Drive service not initialized")
        
        try:
            file = self.drive_service.files().get(
                fileId=file_id,
                fields='id, name, mimeType, modifiedTime, size, parents'
            ).execute()
            return file
        except Exception as e:
            logger.error(f"Error getting file metadata: {e}")
            return {}
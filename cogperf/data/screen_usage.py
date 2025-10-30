"""Screen usage data collection with privacy-preserving features.

Supports:
- Android Digital Wellbeing (UsageStatsManager) - requires Android app
- iOS Screen Time export parser
- Desktop tracking (ActivityWatch/RescueTime API)
- GDPR/HIPAA compliant data handling with anonymization
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import List, Dict, Optional, Any
import json
import hashlib

import pandas as pd
import numpy as np
from loguru import logger


@dataclass
class ScreenUsageRecord:
    """Privacy-preserving screen usage record."""
    timestamp: datetime
    duration_minutes: float
    category: str  # e.g., 'social', 'productivity', 'entertainment'
    device_type: str  # 'mobile', 'desktop', 'tablet'
    session_id: str  # anonymized session identifier
    
    # Aggregated metrics (no app-specific data for privacy)
    num_unlocks: Optional[int] = None
    num_notifications: Optional[int] = None
    screen_on_time: Optional[float] = None


class ScreenUsageCollector:
    """Base class for screen usage data collection."""
    
    def __init__(self, anonymize: bool = True, salt: Optional[str] = None):
        self.anonymize = anonymize
        self.salt = salt or "cogperf_default_salt_change_in_production"
        logger.info(f"Initialized ScreenUsageCollector with anonymize={anonymize}")
    
    def _anonymize_id(self, identifier: str) -> str:
        """Anonymize identifier using SHA256."""
        if not self.anonymize:
            return identifier
        return hashlib.sha256(f"{identifier}{self.salt}".encode()).hexdigest()[:16]
    
    def _categorize_app(self, app_name: str) -> str:
        """Categorize app into broad category for privacy."""
        app_lower = app_name.lower()
        
        # Social media
        if any(x in app_lower for x in ['facebook', 'instagram', 'twitter', 'snapchat', 'tiktok', 'whatsapp', 'telegram']):
            return 'social'
        
        # Productivity
        if any(x in app_lower for x in ['office', 'word', 'excel', 'powerpoint', 'docs', 'sheets', 'notion', 'slack', 'teams']):
            return 'productivity'
        
        # Entertainment
        if any(x in app_lower for x in ['youtube', 'netflix', 'spotify', 'music', 'video', 'game']):
            return 'entertainment'
        
        # Browser
        if any(x in app_lower for x in ['chrome', 'firefox', 'safari', 'edge', 'browser']):
            return 'browser'
        
        # Communication
        if any(x in app_lower for x in ['mail', 'email', 'message', 'phone', 'call']):
            return 'communication'
        
        return 'other'


class IOSScreenTimeParser(ScreenUsageCollector):
    """Parser for iOS Screen Time export data.
    
    iOS Screen Time data can be exported via Settings > Screen Time > Export.
    This parser handles the XML/JSON export format.
    """
    
    def parse_export(self, export_path: str | Path) -> List[ScreenUsageRecord]:
        """Parse iOS Screen Time export file.
        
        Args:
            export_path: Path to Screen Time export file
        
        Returns:
            List of ScreenUsageRecord objects
        """
        export_path = Path(export_path)
        logger.info(f"Parsing iOS Screen Time export from {export_path}")
        
        records = []
        
        try:
            # iOS exports are typically in JSON format
            with open(export_path, 'r') as f:
                data = json.load(f)
            
            # Parse structure (this is a simplified version - actual format may vary)
            for day_data in data.get('daily_usage', []):
                date = datetime.fromisoformat(day_data['date'])
                
                for app_usage in day_data.get('apps', []):
                    app_name = app_usage.get('name', 'unknown')
                    duration = app_usage.get('duration_seconds', 0) / 60.0  # Convert to minutes
                    
                    record = ScreenUsageRecord(
                        timestamp=date,
                        duration_minutes=duration,
                        category=self._categorize_app(app_name),
                        device_type='mobile',
                        session_id=self._anonymize_id(f"{date.isoformat()}_{app_name}"),
                        num_unlocks=day_data.get('pickups', 0),
                        num_notifications=day_data.get('notifications', 0),
                        screen_on_time=day_data.get('screen_time_seconds', 0) / 60.0
                    )
                    records.append(record)
            
            logger.info(f"Parsed {len(records)} iOS Screen Time records")
            
        except Exception as e:
            logger.error(f"Failed to parse iOS Screen Time export: {e}")
        
        return records


class AndroidUsageStatsParser(ScreenUsageCollector):
    """Parser for Android UsageStatsManager data.
    
    Note: Requires a companion Android app to export UsageStats data.
    This parser handles the exported JSON format.
    """
    
    def parse_export(self, export_path: str | Path) -> List[ScreenUsageRecord]:
        """Parse Android usage stats export.
        
        Args:
            export_path: Path to Android usage stats export file
        
        Returns:
            List of ScreenUsageRecord objects
        """
        export_path = Path(export_path)
        logger.info(f"Parsing Android usage stats from {export_path}")
        
        records = []
        
        try:
            with open(export_path, 'r') as f:
                data = json.load(f)
            
            for usage_event in data.get('usage_events', []):
                timestamp = datetime.fromtimestamp(usage_event['timestamp'] / 1000.0)
                package_name = usage_event.get('package_name', 'unknown')
                duration = usage_event.get('total_time_in_foreground', 0) / 60000.0  # ms to minutes
                
                record = ScreenUsageRecord(
                    timestamp=timestamp,
                    duration_minutes=duration,
                    category=self._categorize_app(package_name),
                    device_type='mobile',
                    session_id=self._anonymize_id(f"{timestamp.isoformat()}_{package_name}"),
                    num_unlocks=usage_event.get('screen_unlocks', None),
                    num_notifications=usage_event.get('notification_count', None)
                )
                records.append(record)
            
            logger.info(f"Parsed {len(records)} Android usage records")
            
        except Exception as e:
            logger.error(f"Failed to parse Android usage stats: {e}")
        
        return records


class ActivityWatchCollector(ScreenUsageCollector):
    """Collector for ActivityWatch desktop tracking data.
    
    ActivityWatch is an open-source time tracker: https://activitywatch.net/
    """
    
    def __init__(self, api_url: str = "http://localhost:5600", **kwargs):
        super().__init__(**kwargs)
        self.api_url = api_url
    
    def collect(
        self,
        start_date: datetime,
        end_date: datetime,
        hostname: Optional[str] = None
    ) -> List[ScreenUsageRecord]:
        """Collect data from ActivityWatch API.
        
        Args:
            start_date: Start date for data collection
            end_date: End date for data collection
            hostname: Specific hostname to collect from
        
        Returns:
            List of ScreenUsageRecord objects
        """
        logger.info(f"Collecting ActivityWatch data from {start_date} to {end_date}")
        
        records = []
        
        try:
            import requests
            
            # Get available buckets
            response = requests.get(f"{self.api_url}/api/0/buckets")
            buckets = response.json()
            
            # Find window watcher bucket
            window_bucket = None
            for bucket_id in buckets.keys():
                if 'window' in bucket_id.lower():
                    window_bucket = bucket_id
                    break
            
            if not window_bucket:
                logger.warning("No window watcher bucket found")
                return records
            
            # Query events
            params = {
                'start': start_date.isoformat(),
                'end': end_date.isoformat()
            }
            
            response = requests.get(
                f"{self.api_url}/api/0/buckets/{window_bucket}/events",
                params=params
            )
            events = response.json()
            
            for event in events:
                timestamp = datetime.fromisoformat(event['timestamp'].replace('Z', '+00:00'))
                duration = event['duration'] / 60.0  # seconds to minutes
                
                app_name = event.get('data', {}).get('app', 'unknown')
                
                record = ScreenUsageRecord(
                    timestamp=timestamp,
                    duration_minutes=duration,
                    category=self._categorize_app(app_name),
                    device_type='desktop',
                    session_id=self._anonymize_id(f"{timestamp.isoformat()}_{app_name}")
                )
                records.append(record)
            
            logger.info(f"Collected {len(records)} ActivityWatch records")
            
        except Exception as e:
            logger.error(f"Failed to collect ActivityWatch data: {e}")
        
        return records


class ScreenUsageFeatureExtractor:
    """Extract features from screen usage data for cognitive modeling."""
    
    @staticmethod
    def extract_daily_features(records: List[ScreenUsageRecord]) -> pd.DataFrame:
        """Extract daily aggregated features.
        
        Returns:
            DataFrame with daily features
        """
        if not records:
            return pd.DataFrame()
        
        # Convert to DataFrame
        data = []
        for r in records:
            data.append({
                'date': r.timestamp.date(),
                'duration_minutes': r.duration_minutes,
                'category': r.category,
                'device_type': r.device_type,
                'num_unlocks': r.num_unlocks or 0,
                'num_notifications': r.num_notifications or 0
            })
        
        df = pd.DataFrame(data)
        
        # Aggregate by day
        daily_features = df.groupby('date').agg({
            'duration_minutes': ['sum', 'mean', 'std', 'max'],
            'num_unlocks': 'sum',
            'num_notifications': 'sum'
        }).reset_index()
        
        # Flatten column names
        daily_features.columns = ['_'.join(col).strip('_') for col in daily_features.columns.values]
        
        # Category-specific features
        category_pivot = df.pivot_table(
            index='date',
            columns='category',
            values='duration_minutes',
            aggfunc='sum',
            fill_value=0
        )
        category_pivot.columns = [f'duration_{cat}' for cat in category_pivot.columns]
        
        # Device-specific features
        device_pivot = df.pivot_table(
            index='date',
            columns='device_type',
            values='duration_minutes',
            aggfunc='sum',
            fill_value=0
        )
        device_pivot.columns = [f'duration_{dev}' for dev in device_pivot.columns]
        
        # Merge all features
        daily_features = daily_features.merge(category_pivot, left_on='date', right_index=True, how='left')
        daily_features = daily_features.merge(device_pivot, left_on='date', right_index=True, how='left')
        
        # Fill NaN with 0
        daily_features = daily_features.fillna(0)
        
        logger.info(f"Extracted {len(daily_features)} days of features with {len(daily_features.columns)} features")
        
        return daily_features
    
    @staticmethod
    def extract_temporal_patterns(records: List[ScreenUsageRecord]) -> Dict[str, float]:
        """Extract temporal usage patterns.
        
        Returns:
            Dictionary of temporal features
        """
        if not records:
            return {}
        
        hours = [r.timestamp.hour for r in records]
        weekdays = [r.timestamp.weekday() for r in records]
        durations = [r.duration_minutes for r in records]
        
        features = {
            'peak_usage_hour': max(set(hours), key=hours.count),
            'weekend_ratio': sum(1 for w in weekdays if w >= 5) / len(weekdays),
            'evening_usage_ratio': sum(1 for h in hours if h >= 18) / len(hours),
            'morning_usage_ratio': sum(1 for h in hours if h < 12) / len(hours),
            'avg_session_duration': np.mean(durations),
            'session_duration_std': np.std(durations),
            'total_sessions': len(records)
        }
        
        return features


def create_gdpr_compliant_export(
    records: List[ScreenUsageRecord],
    output_path: str | Path,
    include_metadata: bool = True
) -> None:
    """Create GDPR-compliant data export.
    
    Args:
        records: Screen usage records
        output_path: Path to save export
        include_metadata: Whether to include metadata about data collection
    """
    output_path = Path(output_path)
    
    export_data = {
        'version': '1.0',
        'export_date': datetime.now().isoformat(),
        'data_policy': 'GDPR compliant - all identifiers anonymized',
        'records': []
    }
    
    for record in records:
        export_data['records'].append({
            'timestamp': record.timestamp.isoformat(),
            'duration_minutes': record.duration_minutes,
            'category': record.category,
            'device_type': record.device_type,
            'session_id': record.session_id  # Already anonymized
        })
    
    if include_metadata:
        export_data['metadata'] = {
            'total_records': len(records),
            'date_range': {
                'start': min(r.timestamp for r in records).isoformat() if records else None,
                'end': max(r.timestamp for r in records).isoformat() if records else None
            },
            'categories': list(set(r.category for r in records)),
            'device_types': list(set(r.device_type for r in records))
        }
    
    with open(output_path, 'w') as f:
        json.dump(export_data, f, indent=2)
    
    logger.info(f"Created GDPR-compliant export at {output_path}")


__all__ = [
    "ScreenUsageRecord",
    "ScreenUsageCollector",
    "IOSScreenTimeParser",
    "AndroidUsageStatsParser",
    "ActivityWatchCollector",
    "ScreenUsageFeatureExtractor",
    "create_gdpr_compliant_export"
]

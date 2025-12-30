"""
Tile Provider Configuration Manager
Handles tile providers with optional API key support
"""

import os
import yaml
from pathlib import Path
from typing import Dict, Optional
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class TileProviderManager:
    """
    Manage tile providers and API keys
    """
    
    def __init__(self, config_path: str = "configs/map_tiles_config.yaml"):
        """
        Initialize tile provider manager
        
        Args:
            config_path: Path to tile configuration YAML
        """
        self.config_path = Path(config_path)
        self.config = self._load_config()
        self.providers = self.config.get('providers', {})
        
    def _load_config(self) -> Dict:
        """Load tile configuration from YAML"""
        if not self.config_path.exists():
            logger.warning(f"Config file not found: {self.config_path}")
            return self._get_default_config()
        
        with open(self.config_path, 'r', encoding='utf-8') as f:
            config = yaml.safe_load(f)
        
        logger.info(f"Loaded {len(config.get('providers', {}))} tile providers")
        return config
    
    def _get_default_config(self) -> Dict:
        """Get default configuration (free providers only)"""
        return {
            'default_provider': 'openstreetmap',
            'providers': {
                'openstreetmap': {
                    'name': 'OpenStreetMap',
                    'tiles': 'OpenStreetMap',
                    'attribution': 'OpenStreetMap contributors',
                    'api_key_required': False
                },
                'esri_satellite': {
                    'name': 'ESRI Satellite',
                    'tiles': 'https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}',
                    'attribution': 'Esri',
                    'api_key_required': False
                }
            }
        }
    
    def get_provider(self, provider_name: str) -> Optional[Dict]:
        """
        Get tile provider configuration
        
        Args:
            provider_name: Name of provider (e.g., 'openstreetmap', 'mapbox_satellite')
            
        Returns:
            Provider configuration dict or None
        """
        provider = self.providers.get(provider_name)
        
        if not provider:
            logger.error(f"Provider '{provider_name}' not found")
            return None
        
        # Check if API key is required
        if provider.get('api_key_required', False):
            api_key_env = provider.get('api_key_env')
            api_key = os.getenv(api_key_env)
            
            if not api_key:
                logger.warning(f"⚠️  API key required for '{provider_name}'")
                logger.warning(f"   Set environment variable: {api_key_env}")
                logger.warning(f"   Signup: {provider.get('signup_url', 'N/A')}")
                return None
            
            # Inject API key into tiles URL
            tiles_url = provider.get('tiles', '')
            if '{api_key}' in tiles_url:
                provider = provider.copy()
                provider['tiles'] = tiles_url.replace('{api_key}', api_key)
                logger.info(f"✅ API key loaded for '{provider_name}'")
        else:
            logger.info(f"✅ Using free provider: '{provider_name}'")
        
        return provider
    
    def get_available_providers(self, include_premium: bool = False) -> list:
        """
        Get list of available providers
        
        Args:
            include_premium: Include providers requiring API keys
            
        Returns:
            List of available provider names
        """
        available = []
        
        for name, config in self.providers.items():
            requires_key = config.get('api_key_required', False)
            
            if not requires_key:
                # Free provider, always available
                available.append(name)
            elif include_premium:
                # Check if API key is set
                api_key_env = config.get('api_key_env')
                if api_key_env and os.getenv(api_key_env):
                    available.append(name)
        
        return available
    
    def print_provider_info(self, provider_name: str):
        """Print detailed information about a provider"""
        provider = self.providers.get(provider_name)
        
        if not provider:
            print(f"❌ Provider '{provider_name}' not found")
            return
        
        print(f"\n{'='*60}")
        print(f"Provider: {provider.get('name', provider_name)}")
        print(f"{'='*60}")
        print(f"ID: {provider_name}")
        print(f"API Key Required: {'✅ Yes' if provider.get('api_key_required') else '❌ No'}")
        
        if provider.get('api_key_required'):
            print(f"Environment Variable: {provider.get('api_key_env', 'N/A')}")
            print(f"Signup URL: {provider.get('signup_url', 'N/A')}")
        
        print(f"Cost: {provider.get('cost', 'N/A')}")
        print(f"Rate Limit: {provider.get('rate_limit', 'N/A')}")
        print(f"Use Case: {provider.get('use_case', 'N/A')}")
        print(f"Attribution: {provider.get('attribution', 'N/A')}")
        
        if provider.get('note'):
            print(f"\nNote: {provider['note']}")
        
        print(f"{'='*60}\n")
    
    def list_all_providers(self):
        """List all available providers with status"""
        print("\n🗺️  Available Tile Providers:")
        print("="*70)
        
        free_providers = []
        premium_available = []
        premium_unavailable = []
        
        for name, config in self.providers.items():
            requires_key = config.get('api_key_required', False)
            
            if not requires_key:
                free_providers.append(name)
            else:
                api_key_env = config.get('api_key_env')
                if api_key_env and os.getenv(api_key_env):
                    premium_available.append(name)
                else:
                    premium_unavailable.append(name)
        
        # Print free providers
        if free_providers:
            print("\n✅ FREE Providers (No API Key):")
            for name in free_providers:
                provider = self.providers[name]
                print(f"   • {name:<25} - {provider.get('name', 'N/A')}")
        
        # Print available premium providers
        if premium_available:
            print("\n✅ PREMIUM Providers (API Key Configured):")
            for name in premium_available:
                provider = self.providers[name]
                print(f"   • {name:<25} - {provider.get('name', 'N/A')}")
        
        # Print unavailable premium providers
        if premium_unavailable:
            print("\n⚠️  PREMIUM Providers (API Key Required):")
            for name in premium_unavailable:
                provider = self.providers[name]
                env_var = provider.get('api_key_env', 'N/A')
                print(f"   • {name:<25} - {provider.get('name', 'N/A')}")
                print(f"     └─ Set {env_var} to enable")
        
        print("="*70)
        
        # Print recommendation
        print("\n💡 Recommendation for this project:")
        rec = self.config.get('recommendations', {}).get('research_education', {})
        print(f"   Primary: {rec.get('primary', 'openstreetmap')}")
        print(f"   Satellite: {rec.get('satellite', 'esri_satellite')}")
        print(f"   Terrain: {rec.get('terrain', 'esri_topo')}")
        print()


def main():
    """Example usage"""
    import argparse
    
    parser = argparse.ArgumentParser(description="Manage tile providers")
    parser.add_argument('--list', action='store_true',
                        help='List all providers')
    parser.add_argument('--info', type=str,
                        help='Show detailed info for a provider')
    parser.add_argument('--test', type=str,
                        help='Test if provider is available')
    
    args = parser.parse_args()
    
    manager = TileProviderManager()
    
    if args.list:
        manager.list_all_providers()
    elif args.info:
        manager.print_provider_info(args.info)
    elif args.test:
        provider = manager.get_provider(args.test)
        if provider:
            print(f"✅ Provider '{args.test}' is available!")
            print(f"   Tiles URL: {provider.get('tiles', 'N/A')}")
        else:
            print(f"❌ Provider '{args.test}' is not available")
    else:
        # Default: show summary
        manager.list_all_providers()


if __name__ == "__main__":
    main()

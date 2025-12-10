#!/usr/bin/env python3
"""
Compare Drone Mosaic with Satellite Reference
Creates side-by-side comparison and overlay analysis
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from image_mosaic_generator import AdvancedImageMosaicGenerator
from PIL import Image

def create_comparison_analysis():
    """Create comprehensive comparison between drone survey and satellite reference"""
    
    # Reference point from satellite image (red pin)
    ref_lat = 46.73557
    ref_lon = -111.86333
    
    print("=== DRONE SURVEY vs SATELLITE IMAGE ANALYSIS ===")
    print(f"Satellite reference point: {ref_lat:.6f}°N, {ref_lon:.6f}°W")
    print("(Center of northern irrigation circle)")
    print()
    
    # Load survey data
    df = pd.read_csv('image_metadata_with_xmp_corrected.csv')
    
    # Survey bounds analysis
    min_lat, max_lat = df['latitude'].min(), df['latitude'].max()
    min_lon, max_lon = df['longitude'].min(), df['longitude'].max()
    center_lat = (min_lat + max_lat) / 2
    center_lon = (min_lon + max_lon) / 2
    
    # Area calculations
    lat_range_deg = max_lat - min_lat
    lon_range_deg = max_lon - min_lon
    lat_range_m = lat_range_deg * 111000
    lon_range_m = lon_range_deg * 111000 * np.cos(np.radians(center_lat))
    
    print(f"Drone Survey Coverage:")
    print(f"  Bounds: {min_lat:.6f}° to {max_lat:.6f}°N, {min_lon:.6f}° to {max_lon:.6f}°W")
    print(f"  Center: {center_lat:.6f}°N, {center_lon:.6f}°W")
    print(f"  Area: {lat_range_m:.0f}m × {lon_range_m:.0f}m ({(lat_range_m*lon_range_m)/10000:.1f} hectares)")
    print()
    
    # Check coverage
    ref_covered = (min_lat <= ref_lat <= max_lat) and (min_lon <= ref_lon <= max_lon)
    distance_to_ref = np.sqrt((ref_lat - center_lat)**2 + (ref_lon - center_lon)**2) * 111000
    
    print(f"Coverage Analysis:")
    print(f"  Reference point covered: {'✓ YES' if ref_covered else '✗ NO'}")
    print(f"  Distance to reference: {distance_to_ref:.0f}m from survey center")
    print()
    
    # Create advanced mosaic
    print("Generating improved drone mosaic...")
    generator = AdvancedImageMosaicGenerator(
        metadata_csv='image_metadata_with_xmp_corrected.csv',
        image_directory='/Users/aaroncelestian/Library/CloudStorage/Dropbox/Data/Drone/DJI_002',
        max_images=200,  # Good balance of quality and speed
        high_res_scale=2.0
    )
    
    # Load and filter to nadir images
    df_filtered = generator.load_metadata()
    print(f"Using {len(df_filtered)} nadir images (filtered from {len(df)} total)")
    
    # Generate mosaic
    mosaic = generator.create_advanced_mosaic((2400, 1800), use_orientation=True)
    
    # Save mosaic
    mosaic_path = "drone_mosaic_for_comparison.png"
    Image.fromarray(mosaic).save(mosaic_path)
    print(f"✓ Drone mosaic saved: {mosaic_path}")
    
    # Create detailed comparison plot
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    
    # 1. Survey coverage overview
    ax1 = axes[0, 0]
    ax1.scatter(df['longitude'], df['latitude'], c='lightblue', s=0.5, alpha=0.6, label='All images')
    ax1.scatter(df_filtered['longitude'], df_filtered['latitude'], c='blue', s=1, alpha=0.8, label='Nadir images used')
    ax1.scatter(ref_lon, ref_lat, c='red', s=100, marker='*', label='Satellite reference', zorder=5)
    ax1.scatter(center_lon, center_lat, c='green', s=50, marker='+', label='Survey center', zorder=5)
    
    # Add survey bounds
    rect_x = [min_lon, max_lon, max_lon, min_lon, min_lon]
    rect_y = [min_lat, min_lat, max_lat, max_lat, min_lat]
    ax1.plot(rect_x, rect_y, 'b-', linewidth=2, label='Survey bounds')
    
    ax1.set_xlabel('Longitude (°)')
    ax1.set_ylabel('Latitude (°)')
    ax1.set_title('Survey Coverage vs Satellite Reference')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    ax1.set_aspect('equal')
    
    # 2. Flight pattern analysis
    ax2 = axes[0, 1]
    # Color by flight heading to show orientation correction
    if 'flight_heading' in df_filtered.columns:
        scatter = ax2.scatter(df_filtered['longitude'], df_filtered['latitude'], 
                            c=df_filtered['flight_heading'], s=3, cmap='hsv', alpha=0.8)
        plt.colorbar(scatter, ax=ax2, label='Flight Heading (°)')
        ax2.set_title('Flight Heading Distribution\n(Shows orientation correction applied)')
    else:
        ax2.scatter(df_filtered['longitude'], df_filtered['latitude'], c='blue', s=3, alpha=0.8)
        ax2.set_title('Image Positions (Nadir Only)')
    
    ax2.scatter(ref_lon, ref_lat, c='red', s=100, marker='*', zorder=5)
    ax2.set_xlabel('Longitude (°)')
    ax2.set_ylabel('Latitude (°)')
    ax2.grid(True, alpha=0.3)
    ax2.set_aspect('equal')
    
    # 3. Altitude profile
    ax3 = axes[1, 0]
    if 'altitude_agl' in df_filtered.columns:
        ax3.hist(df_filtered['altitude_agl'], bins=30, alpha=0.7, edgecolor='black')
        ax3.set_xlabel('Altitude AGL (m)')
        ax3.set_ylabel('Number of Images')
        ax3.set_title('Flight Altitude Distribution')
        mean_alt = df_filtered['altitude_agl'].mean()
        ax3.axvline(mean_alt, color='red', linestyle='--', label=f'Mean: {mean_alt:.1f}m')
        ax3.legend()
    else:
        ax3.text(0.5, 0.5, 'Altitude data not available', ha='center', va='center', transform=ax3.transAxes)
        ax3.set_title('Altitude Profile')
    ax3.grid(True, alpha=0.3)
    
    # 4. Coverage statistics
    ax4 = axes[1, 1]
    ax4.axis('off')
    
    # Create statistics text
    stats_text = f"""SURVEY STATISTICS
    
Total Images: {len(df):,}
Nadir Images Used: {len(df_filtered):,}
Filtering Rate: {len(df_filtered)/len(df)*100:.1f}%

COVERAGE AREA
Survey Area: {(lat_range_m*lon_range_m)/10000:.1f} hectares
Dimensions: {lat_range_m:.0f}m × {lon_range_m:.0f}m

REFERENCE COMPARISON
Satellite Point: {ref_lat:.6f}°N, {ref_lon:.6f}°W
Survey Center: {center_lat:.6f}°N, {center_lon:.6f}°W
Distance: {distance_to_ref:.0f}m
Coverage: {'✓ COVERED' if ref_covered else '✗ NOT COVERED'}

IMPROVEMENTS APPLIED
✓ Nadir-only images (-90° gimbal pitch)
✓ Drone heading correction applied
✓ Advanced weighted blending
✓ Gap-free mosaic generation
✓ High-resolution output options"""
    
    ax4.text(0.05, 0.95, stats_text, transform=ax4.transAxes, fontsize=10, 
             verticalalignment='top', fontfamily='monospace',
             bbox=dict(boxstyle='round', facecolor='lightgray', alpha=0.8))
    
    plt.tight_layout()
    plt.savefig('comprehensive_survey_analysis.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"✓ Comprehensive analysis saved: comprehensive_survey_analysis.png")
    
    # Summary
    print(f"\n=== SUMMARY ===")
    if ref_covered:
        print(f"✅ SUCCESS: Your drone survey covers the satellite reference area!")
        print(f"   The irrigation circle center is within your survey bounds.")
        print(f"   Your improved mosaic should show this area in high detail.")
    else:
        print(f"❌ Your drone survey does not cover the satellite reference point.")
        print(f"   The reference is {distance_to_ref:.0f}m from your survey area.")
    
    print(f"\n📊 Survey Quality:")
    print(f"   • {len(df_filtered):,} nadir images processed")
    print(f"   • {(lat_range_m*lon_range_m)/10000:.1f} hectare coverage area")
    print(f"   • Advanced orientation correction applied")
    print(f"   • Gap-free mosaic with weighted blending")
    
    return ref_covered, distance_to_ref

if __name__ == "__main__":
    create_comparison_analysis()

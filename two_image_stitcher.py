#!/usr/bin/env python3
"""
Two-Image Stitcher for DNG Files
Specifically designed to stitch two drone images with overlapping orange Home Depot bucket.
"""

import cv2
import numpy as np
import rawpy
import os
from pathlib import Path
import matplotlib.pyplot as plt
import argparse

class TwoImageStitcher:
    def __init__(self):
        self.sift = cv2.SIFT_create(nfeatures=2000)
        self.matcher = cv2.BFMatcher()
        
    def load_dng_image(self, dng_path):
        """Load and process DNG file to RGB image"""
        print(f"Loading DNG file: {dng_path}")
        
        if not os.path.exists(dng_path):
            raise FileNotFoundError(f"DNG file not found: {dng_path}")
            
        try:
            with rawpy.imread(dng_path) as raw:
                # Process RAW to RGB
                rgb = raw.postprocess(
                    use_camera_wb=True,
                    half_size=False,  # Full resolution
                    no_auto_bright=True,
                    output_bps=8
                )
            print(f"Loaded image shape: {rgb.shape}")
            return rgb
            
        except Exception as e:
            print(f"Error loading DNG file: {e}")
            raise
    
    def resize_for_processing(self, image, max_dimension=2000):
        """Resize image for faster processing while maintaining aspect ratio"""
        h, w = image.shape[:2]
        if max(h, w) > max_dimension:
            scale = max_dimension / max(h, w)
            new_w = int(w * scale)
            new_h = int(h * scale)
            resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)
            print(f"Resized from {w}x{h} to {new_w}x{new_h} (scale: {scale:.3f})")
            return resized, scale
        return image, 1.0
    
    def detect_and_match_features(self, img1, img2):
        """Detect SIFT features and match between images"""
        print("Converting images to grayscale...")
        gray1 = cv2.cvtColor(img1, cv2.COLOR_RGB2GRAY)
        gray2 = cv2.cvtColor(img2, cv2.COLOR_RGB2GRAY)
        
        print("Detecting SIFT features...")
        kp1, des1 = self.sift.detectAndCompute(gray1, None)
        kp2, des2 = self.sift.detectAndCompute(gray2, None)
        
        print(f"Found {len(kp1)} features in image 1")
        print(f"Found {len(kp2)} features in image 2")
        
        if des1 is None or des2 is None:
            raise ValueError("No features detected in one or both images")
        
        print("Matching features...")
        matches = self.matcher.knnMatch(des1, des2, k=2)
        
        # Apply Lowe's ratio test
        good_matches = []
        for match_pair in matches:
            if len(match_pair) == 2:
                m, n = match_pair
                if m.distance < 0.7 * n.distance:
                    good_matches.append(m)
        
        print(f"Found {len(good_matches)} good matches after ratio test")
        
        if len(good_matches) < 10:
            raise ValueError(f"Insufficient matches found: {len(good_matches)}")
        
        return kp1, kp2, good_matches
    
    def find_homography(self, kp1, kp2, matches):
        """Calculate homography matrix from matched features"""
        print("Calculating homography...")
        
        # Extract matched points
        src_pts = np.float32([kp1[m.queryIdx].pt for m in matches]).reshape(-1, 1, 2)
        dst_pts = np.float32([kp2[m.trainIdx].pt for m in matches]).reshape(-1, 1, 2)
        
        # Find homography using RANSAC
        homography, mask = cv2.findHomography(
            src_pts, dst_pts, 
            cv2.RANSAC, 
            ransacReprojThreshold=5.0,
            confidence=0.99
        )
        
        inliers = np.sum(mask)
        print(f"Homography found with {inliers}/{len(matches)} inliers")
        
        if homography is None:
            raise ValueError("Could not compute homography")
        
        return homography, mask
    
    def stitch_images(self, img1, img2, homography):
        """Stitch two images using the computed homography"""
        print("Stitching images...")
        
        h1, w1 = img1.shape[:2]
        h2, w2 = img2.shape[:2]
        
        # Get corners of both images
        corners1 = np.float32([[0, 0], [w1, 0], [w1, h1], [0, h1]]).reshape(-1, 1, 2)
        corners2 = np.float32([[0, 0], [w2, 0], [w2, h2], [0, h2]]).reshape(-1, 1, 2)
        
        # Transform corners of image 1
        corners1_transformed = cv2.perspectiveTransform(corners1, homography)
        
        # Combine all corners to find output canvas size
        all_corners = np.concatenate((corners2, corners1_transformed), axis=0)
        
        # Find bounding box
        x_min = int(np.min(all_corners[:, 0, 0]))
        y_min = int(np.min(all_corners[:, 0, 1]))
        x_max = int(np.max(all_corners[:, 0, 0]))
        y_max = int(np.max(all_corners[:, 0, 1]))
        
        # Calculate output size and translation
        output_width = x_max - x_min
        output_height = y_max - y_min
        
        print(f"Output canvas size: {output_width}x{output_height}")
        
        # Create translation matrix to handle negative coordinates
        translation = np.array([[1, 0, -x_min],
                               [0, 1, -y_min],
                               [0, 0, 1]], dtype=np.float32)
        
        # Apply translation to homography
        homography_translated = translation @ homography
        
        # Warp image 1
        warped_img1 = cv2.warpPerspective(img1, homography_translated, 
                                         (output_width, output_height))
        
        # Create canvas and place image 2
        result = np.zeros((output_height, output_width, 3), dtype=np.uint8)
        
        # Place image 2 at translated position
        y_offset = -y_min
        x_offset = -x_min
        
        # Ensure we don't go out of bounds
        y_end = min(y_offset + h2, output_height)
        x_end = min(x_offset + w2, output_width)
        
        if y_offset >= 0 and x_offset >= 0:
            result[y_offset:y_end, x_offset:x_end] = img2[:y_end-y_offset, :x_end-x_offset]
        
        # Blend the warped image 1
        mask = (warped_img1.sum(axis=2) > 0)
        result[mask] = warped_img1[mask]
        
        print("Stitching completed")
        return result
    
    def create_debug_visualization(self, img1, img2, kp1, kp2, matches, mask, output_path):
        """Create visualization showing matched features"""
        print("Creating debug visualization...")
        
        # Filter matches by inliers
        good_matches = [matches[i] for i in range(len(matches)) if mask[i]]
        
        # Create match visualization
        match_img = cv2.drawMatches(
            cv2.cvtColor(img1, cv2.COLOR_RGB2BGR), kp1,
            cv2.cvtColor(img2, cv2.COLOR_RGB2BGR), kp2,
            good_matches[:50],  # Show top 50 matches
            None,
            flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS
        )
        
        # Save debug image
        debug_path = output_path.replace('.', '_matches.')
        cv2.imwrite(debug_path, match_img)
        print(f"Debug visualization saved: {debug_path}")
    
    def stitch_two_images(self, img1_path, img2_path, output_path="stitched_result.jpg"):
        """Main stitching pipeline for two images"""
        try:
            # Load images
            print("=== Loading Images ===")
            img1 = self.load_dng_image(img1_path)
            img2 = self.load_dng_image(img2_path)
            
            # Resize for processing
            print("\n=== Resizing for Processing ===")
            img1_resized, scale1 = self.resize_for_processing(img1)
            img2_resized, scale2 = self.resize_for_processing(img2)
            
            # Detect and match features
            print("\n=== Feature Detection and Matching ===")
            kp1, kp2, matches = self.detect_and_match_features(img1_resized, img2_resized)
            
            # Find homography
            print("\n=== Computing Homography ===")
            homography, mask = self.find_homography(kp1, kp2, matches)
            
            # Create debug visualization
            self.create_debug_visualization(img1_resized, img2_resized, kp1, kp2, matches, mask, output_path)
            
            # Stitch images
            print("\n=== Stitching Images ===")
            result = self.stitch_images(img1_resized, img2_resized, homography)
            
            # Save result
            print(f"\n=== Saving Result ===")
            result_bgr = cv2.cvtColor(result, cv2.COLOR_RGB2BGR)
            cv2.imwrite(output_path, result_bgr)
            print(f"Stitched image saved: {output_path}")
            
            return result
            
        except Exception as e:
            print(f"Error during stitching: {e}")
            raise

def main():
    parser = argparse.ArgumentParser(description='Stitch two DNG drone images')
    parser.add_argument('image1', help='Path to first DNG image')
    parser.add_argument('image2', help='Path to second DNG image')
    parser.add_argument('--output', '-o', default='stitched_result.jpg', 
                       help='Output path for stitched image')
    
    args = parser.parse_args()
    
    stitcher = TwoImageStitcher()
    
    try:
        result = stitcher.stitch_two_images(args.image1, args.image2, args.output)
        print(f"\nSuccess! Stitched image shape: {result.shape}")
        
    except Exception as e:
        print(f"Stitching failed: {e}")
        return 1
    
    return 0

if __name__ == "__main__":
    exit(main())

##
##import os
##import cv2
##import numpy as np
##import pandas as pd
##from skimage.feature import graycomatrix, graycoprops
##from skimage.filters import laplace
##from skimage.measure import shannon_entropy
##from radiomics import featureextractor
##import SimpleITK as sitk
##
### Function to extract GLCM features
##def extract_glcm_features(image, distances=[1], angles=[0, np.pi/4, np.pi/2, 3*np.pi/4]):
##    glcm = graycomatrix(image, distances=distances, angles=angles, levels=256, symmetric=True, normed=True)
##    features = {
##        'GLCM_Contrast': np.mean(graycoprops(glcm, 'contrast')),
##        'GLCM_Dissimilarity': np.mean(graycoprops(glcm, 'dissimilarity')),
##        'GLCM_Homogeneity': np.mean(graycoprops(glcm, 'homogeneity')),
##        'GLCM_Energy': np.mean(graycoprops(glcm, 'energy')),
##        'GLCM_Correlation': np.mean(graycoprops(glcm, 'correlation')),
##        'GLCM_ASM': np.mean(graycoprops(glcm, 'ASM'))
##    }
##    return features
##
### Function to extract first-order statistical features
##def extract_first_order_features(image):
##    features = {
##        'FirstOrder_Mean': np.mean(image),
##        'FirstOrder_Variance': np.var(image),
##        'FirstOrder_Median': np.median(image),
##        'FirstOrder_Min': np.min(image),
##        'FirstOrder_Max': np.max(image),
##        'FirstOrder_Entropy': shannon_entropy(image)
##    }
##    return features
##
### Function to apply Laplacian of Gaussian (LoG) filter and extract energy feature
##def extract_log_features(image):
##    log_filtered = laplace(image)  # Applying Laplacian filter
##    log_energy = np.sum(log_filtered ** 2)  # Computing energy
##    return {'log-sigma-10-0-mm-3D-Energy': log_energy}
##
### Function to extract GLRLM, GLSZM features using Pyradiomics
##def extract_glrlm_glszm_features(image):
##    mask = (image > 0).astype(np.uint8)  # Creating a binary mask
##
##    if np.all(mask == 1):
##        print("Fixing mask: It contains only `1`s. Adding background.")
##        mask[0, 0] = 0  # Fix for Pyradiomics requiring a non-empty background
##
##    print(f"Unique values in mask: {np.unique(mask)}")
##
##    # Convert to SimpleITK images
##    sitk_image = sitk.GetImageFromArray(image.astype(np.float32))
##    sitk_mask = sitk.GetImageFromArray(mask.astype(np.uint8))
##
##    # Match metadata
##    sitk_mask.CopyInformation(sitk_image)
##
##    # Create Pyradiomics Feature Extractor
##    extractor = featureextractor.RadiomicsFeatureExtractor()
##    extractor.settings['label'] = 1  
##    extractor.settings['force2D'] = True  
##    extractor.settings['force2Ddimension'] = 0  
##
##    # Enable GLRLM & GLSZM features
##    extractor.enableFeatureClassByName('glrlm')
##    extractor.enableFeatureClassByName('glszm')
##
##    try:
##        # Extract features
##        features = extractor.execute(sitk_image, sitk_mask)
##        
##        # Extract relevant GLRLM and GLSZM features
##        selected_features = {
##            'RunLengthNonUniformity': features.get('original_glrlm_RunLengthNonUniformity', np.nan),
##            'LongRunHighGrayLevelEmphasis': features.get('original_glrlm_LongRunHighGrayLevelEmphasis', np.nan),
##            'LongRunEmphasis': features.get('original_glrlm_LongRunEmphasis', np.nan),
##            'GrayLevelNonUniformity': features.get('original_glszm_GrayLevelNonUniformity', np.nan),
##            'LargeAreaEmphasis': features.get('original_glszm_LargeAreaEmphasis', np.nan),
##            'LargeAreaLowGrayLevelEmphasis': features.get('original_glszm_LargeAreaLowGrayLevelEmphasis', np.nan),
##            'ZoneVariance': features.get('original_glszm_ZoneVariance', np.nan),
##            'SizeZoneNonUniformity': features.get('original_glszm_SizeZoneNonUniformity', np.nan)
##        }
##        return selected_features
##    except Exception as e:
##        print(f"Error extracting Pyradiomics features: {e}")
##        return {}
##
### Function to process all images in a folder
##import os
##import cv2
##import numpy as np
##import pandas as pd
##
##def process_folder(folder_path, save_csv=True):
##    all_features = []
##    
##    for filename in os.listdir(folder_path):
##        image_path = os.path.join(folder_path, filename)
##        
##        # Read the image in grayscale
##        image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
##        if image is None:
##            print(f"Skipping {filename}, failed to load.")
##            continue
##        
##        print(f"Processing: {filename}")
##
##        # Extract features
##        first_order_features = extract_first_order_features(image)
##        glcm_features = extract_glcm_features(image)
##        glrlm_glszm_features = extract_glrlm_glszm_features(image)
##        log_features = extract_log_features(image)
##        
##        # Combine all features into a single dictionary
##        features = {
##            'Image_Name': filename,
##            **first_order_features,
##            **glcm_features,
##            **glrlm_glszm_features,
##            **log_features
##        }
##        all_features.append(features)
##    
##    # Convert to DataFrame
##    df = pd.DataFrame(all_features)
##    
##    # Ensure all numeric values are rounded to 3 decimal places
##    for col in df.columns:
##        if df[col].dtype in ['float64', 'float32']:  # Check if column is numeric
##            df[col] = df[col].astype(float).round(3)  # Round values to exactly 3 decimal places
##
##    if save_csv:
##        csv_path = "extractedfeatures1.csv"
##        df.to_csv(csv_path, index=False, float_format="%.3f")  # Enforce 3 decimal places in output
##        print(f"Features saved to {csv_path}")
##    
##    return df
##
### Example usage
##folder_path = "Type_1" 
##features_df = process_folder(folder_path)
##print(features_df.head())





import os
import cv2
import numpy as np
import pandas as pd
from skimage.feature import graycomatrix, graycoprops
from skimage.filters import laplace
from skimage.measure import shannon_entropy
from radiomics import featureextractor
import SimpleITK as sitk

# Function to extract GLCM features
def extract_glcm_features(image, distances=[1], angles=[0, np.pi/4, np.pi/2, 3*np.pi/4]):
    glcm = graycomatrix(image, distances=distances, angles=angles, levels=256, symmetric=True, normed=True)
    features = {
        'GLCM_Contrast': np.mean(graycoprops(glcm, 'contrast')),
        'GLCM_Dissimilarity': np.mean(graycoprops(glcm, 'dissimilarity')),
        'GLCM_Homogeneity': np.mean(graycoprops(glcm, 'homogeneity')),
        'GLCM_Energy': np.mean(graycoprops(glcm, 'energy')),
        'GLCM_Correlation': np.mean(graycoprops(glcm, 'correlation')),
        'GLCM_ASM': np.mean(graycoprops(glcm, 'ASM'))
    }
    return features

# Function to extract first-order statistical features
def extract_first_order_features(image):
    features = {
        'FirstOrder_Mean': np.mean(image),
        'FirstOrder_Variance': np.var(image),
        'FirstOrder_Median': np.median(image),
        'FirstOrder_Min': np.min(image),
        'FirstOrder_Max': np.max(image),
        'FirstOrder_Entropy': shannon_entropy(image)
    }
    return features

# Function to apply Laplacian of Gaussian (LoG) filter and extract energy feature
def extract_log_features(image):
    log_filtered = laplace(image)  # Applying Laplacian filter
    log_energy = np.sum(log_filtered ** 2)  # Computing energy
    return {'log-sigma-10-0-mm-3D-Energy': log_energy}

# Function to extract GLRLM, GLSZM features using Pyradiomics
def extract_glrlm_glszm_features(image):
    mask = (image > 0).astype(np.uint8)  # Creating a binary mask

    if np.all(mask == 1):
        print("Fixing mask: It contains only `1`s. Adding background.")
        mask[0, 0] = 0  # Fix for Pyradiomics requiring a non-empty background

    print(f"Unique values in mask: {np.unique(mask)}")

    # Convert to SimpleITK images
    sitk_image = sitk.GetImageFromArray(image.astype(np.float32))
    sitk_mask = sitk.GetImageFromArray(mask.astype(np.uint8))

    # Match metadata
    sitk_mask.CopyInformation(sitk_image)

    # Create Pyradiomics Feature Extractor
    extractor = featureextractor.RadiomicsFeatureExtractor()
    extractor.settings['label'] = 1  
    extractor.settings['force2D'] = True  
    extractor.settings['force2Ddimension'] = 0  

    # Enable GLRLM & GLSZM features
    extractor.enableFeatureClassByName('glrlm')
    extractor.enableFeatureClassByName('glszm')

    try:
        # Extract features
        features = extractor.execute(sitk_image, sitk_mask)
        
        # Extract relevant GLRLM and GLSZM features
        selected_features = {
            'RunLengthNonUniformity': features.get('original_glrlm_RunLengthNonUniformity', 0),
            'LongRunHighGrayLevelEmphasis': features.get('original_glrlm_LongRunHighGrayLevelEmphasis', 0),
            'LongRunEmphasis': features.get('original_glrlm_LongRunEmphasis', 0),
            'GrayLevelNonUniformity': features.get('original_glszm_GrayLevelNonUniformity', 0),
            'LargeAreaEmphasis': features.get('original_glszm_LargeAreaEmphasis', 0),
            'LargeAreaLowGrayLevelEmphasis': features.get('original_glszm_LargeAreaLowGrayLevelEmphasis', 0),
            'ZoneVariance': features.get('original_glszm_ZoneVariance', 0),
            'SizeZoneNonUniformity': features.get('original_glszm_SizeZoneNonUniformity', 0)
        }
        return selected_features
    except Exception as e:
        print(f"Error extracting Pyradiomics features: {e}")
        return {}

# Function to process all images in a folder
def process_folder(folder_path, save_csv=True):
    all_features = []
    
    for filename in os.listdir(folder_path):
        image_path = os.path.join(folder_path, filename)
        
        # Read the image in grayscale
        image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
        if image is None:
            print(f"Skipping {filename}, failed to load.")
            continue
        
        print(f"Processing: {filename}")

        # Extract features
        first_order_features = extract_first_order_features(image)
        glcm_features = extract_glcm_features(image)
        glrlm_glszm_features = extract_glrlm_glszm_features(image)
        log_features = extract_log_features(image)
        
        # Combine all features into a single dictionary
        features = {
            'Image_Name': filename,
            **first_order_features,
            **glcm_features,
            **glrlm_glszm_features,
            **log_features
        }
        all_features.append(features)
    
    # Convert to DataFrame
    df = pd.DataFrame(all_features)
    
    # Convert only numerical columns to integers, leave Image_Name as string
    df.iloc[:, 1:] = df.iloc[:, 1:].fillna(0).astype(int)

    # Save as CSV
    if save_csv:
        csv_path = "extracted_features3.csv"
        df.to_csv(csv_path, index=False)
        print(f"Features saved to {csv_path}")
    
    return df

# Example usage
folder_path = "Type_3" 
features_df = process_folder(folder_path)
print(features_df.head())

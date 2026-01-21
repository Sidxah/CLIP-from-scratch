"""
Evaluation module for CLIP.

This module implements zero-shot classification using CLIP.
The key insight: we can classify images using text descriptions of classes,
without any training on those specific classes!
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm
from typing import List, Dict, Optional, Callable
import numpy as np


class ZeroShotClassifier:
    """
    Zero-Shot Image Classifier using CLIP.
    
    How it works:
    1. Create text prompts for each class: "a photo of a {class}"
    2. Encode all prompts with text encoder → class embeddings
    3. For each image:
       a. Encode image → image embedding
       b. Compute similarity to all class embeddings
       c. Predict class with highest similarity
    
    No training required! The model has never seen labeled examples
    of these classes, but can still classify them using learned
    image-text associations.
    
    Args:
        model: Trained CLIP model
        tokenizer: Text tokenizer
        class_names: List of class names to classify
        templates: List of prompt templates (default: ["a photo of a {}"])
        device: Device to run on
    """
    
    def __init__(
        self,
        model: nn.Module,
        tokenizer: Callable,
        class_names: List[str],
        templates: Optional[List[str]] = None,
        device: str = 'cuda'
    ):
        self.model = model.eval().to(device)
        self.tokenizer = tokenizer
        self.class_names = class_names
        self.device = device
        
        # Default templates
        if templates is None:
            templates = [
                "a photo of a {}",
            ]
        self.templates = templates
        
        # Pre-compute class embeddings
        self.class_embeddings = self._encode_classes()
        print(f"✅ Created classifier for {len(class_names)} classes")
    
    def _encode_classes(self) -> torch.Tensor:
        """
        Encode all class names into embeddings.
        
        For each class, we:
        1. Create prompts using all templates
        2. Encode each prompt
        3. Average the embeddings
        
        This ensemble approach improves robustness.
        
        Returns:
            class_embeddings: (num_classes, embed_dim)
        """
        all_embeddings = []
        
        for class_name in self.class_names:
            # Create prompts from templates
            prompts = [template.format(class_name) for template in self.templates]
            
            # Tokenize
            tokens = self.tokenizer(
                prompts,
                padding='max_length',
                max_length=77,
                truncation=True,
                return_tensors='pt'
            ).to(self.device)
            
            # Encode
            with torch.no_grad():
                embeddings = self.model.encode_text(tokens['input_ids'])
                # Average across templates
                embedding = embeddings.mean(dim=0)
                # Normalize
                embedding = F.normalize(embedding, dim=-1)
            
            all_embeddings.append(embedding)
        
        # Stack into single tensor
        class_embeddings = torch.stack(all_embeddings, dim=0)
        
        return class_embeddings  # (num_classes, embed_dim)
    
    @torch.no_grad()
    def predict(self, images: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Predict classes for a batch of images.
        
        Args:
            images: (batch, 3, 224, 224)
            
        Returns:
            Dictionary with:
            - 'predictions': (batch,) predicted class indices
            - 'confidences': (batch,) confidence scores
            - 'probabilities': (batch, num_classes) all probabilities
        """
        images = images.to(self.device)
        
        # Encode images
        image_embeddings = self.model.encode_image(images)
        
        # Compute similarities
        # (batch, embed_dim) @ (embed_dim, num_classes) → (batch, num_classes)
        similarities = image_embeddings @ self.class_embeddings.T
        
        # Convert to probabilities with softmax
        # Scale up similarities for sharper distribution
        probabilities = F.softmax(similarities * 100, dim=-1)
        
        # Get predictions
        confidences, predictions = probabilities.max(dim=-1)
        
        return {
            'predictions': predictions,
            'confidences': confidences,
            'probabilities': probabilities
        }
    
    def predict_single(self, image: torch.Tensor) -> Dict:
        """
        Predict class for a single image.
        
        Args:
            image: (3, 224, 224) or (1, 3, 224, 224)
            
        Returns:
            Dictionary with prediction details
        """
        if image.dim() == 3:
            image = image.unsqueeze(0)
        
        result = self.predict(image)
        
        pred_idx = result['predictions'][0].item()
        confidence = result['confidences'][0].item()
        probs = result['probabilities'][0].cpu().numpy()
        
        return {
            'class': self.class_names[pred_idx],
            'class_idx': pred_idx,
            'confidence': confidence,
            'all_probabilities': {
                name: float(prob) 
                for name, prob in zip(self.class_names, probs)
            }
        }
    
    @torch.no_grad()
    def evaluate(
        self,
        dataloader: DataLoader,
        label_key: str = 'label'
    ) -> Dict[str, float]:
        """
        Evaluate zero-shot accuracy on a dataset.
        
        Args:
            dataloader: DataLoader with images and labels
            label_key: Key for labels in batch dict (or 'idx' for tuple)
            
        Returns:
            Dictionary with metrics:
            - 'accuracy': Top-1 accuracy
            - 'top5_accuracy': Top-5 accuracy
        """
        correct = 0
        correct_top5 = 0
        total = 0
        
        all_predictions = []
        all_labels = []
        
        for batch in tqdm(dataloader, desc="Evaluating"):
            # Handle different batch formats
            if isinstance(batch, dict):
                images = batch['image'].to(self.device)
                labels = batch[label_key]
            elif isinstance(batch, (tuple, list)):
                images, labels = batch[0].to(self.device), batch[1]
            else:
                raise ValueError(f"Unknown batch format: {type(batch)}")
            
            if isinstance(labels, torch.Tensor):
                labels = labels.to(self.device)
            
            # Encode images
            image_embeddings = self.model.encode_image(images)
            
            # Compute similarities
            similarities = image_embeddings @ self.class_embeddings.T
            
            # Top-1 predictions
            predictions = similarities.argmax(dim=-1)
            
            # Top-5 predictions
            top5_predictions = similarities.topk(5, dim=-1).indices
            
            # Count correct
            if isinstance(labels, torch.Tensor):
                correct += (predictions == labels).sum().item()
                for i, label in enumerate(labels):
                    if label in top5_predictions[i]:
                        correct_top5 += 1
                total += len(labels)
            else:
                for pred, label in zip(predictions, labels):
                    if pred.item() == label:
                        correct += 1
                    total += 1
            
            all_predictions.extend(predictions.cpu().tolist())
            all_labels.extend(labels.cpu().tolist() if isinstance(labels, torch.Tensor) else labels)
        
        accuracy = correct / total
        top5_accuracy = correct_top5 / total
        
        return {
            'accuracy': accuracy,
            'top5_accuracy': top5_accuracy,
            'num_samples': total,
            'predictions': all_predictions,
            'labels': all_labels
        }


def get_imagenet_templates() -> List[str]:
    """
    Get prompt templates used for ImageNet in the CLIP paper.
    
    Using multiple templates improves accuracy by:
    - Reducing sensitivity to exact wording
    - Capturing different perspectives
    - Averaging out noise
    """
    return [
        'a photo of a {}.',
        'a blurry photo of a {}.',
        'a black and white photo of a {}.',
        'a low contrast photo of a {}.',
        'a high contrast photo of a {}.',
        'a bad photo of a {}.',
        'a good photo of a {}.',
        'a photo of a small {}.',
        'a photo of a big {}.',
        'a photo of the {}.',
        'a satellite photo of a {}.',
        'a photo of a hard to see {}.',
        'a bright photo of a {}.',
        'a dark photo of a {}.',
        'a close-up photo of a {}.',
        'a jpeg corrupted photo of a {}.',
    ]


# ==================== CIFAR-10 Classes ====================
CIFAR10_CLASSES = [
    'airplane', 'automobile', 'bird', 'cat', 'deer',
    'dog', 'frog', 'horse', 'ship', 'truck'
]

CIFAR100_CLASSES = [
    'apple', 'aquarium_fish', 'baby', 'bear', 'beaver', 'bed', 'bee', 'beetle',
    'bicycle', 'bottle', 'bowl', 'boy', 'bridge', 'bus', 'butterfly', 'camel',
    'can', 'castle', 'caterpillar', 'cattle', 'chair', 'chimpanzee', 'clock',
    'cloud', 'cockroach', 'couch', 'crab', 'crocodile', 'cup', 'dinosaur',
    'dolphin', 'elephant', 'flatfish', 'forest', 'fox', 'girl', 'hamster',
    'house', 'kangaroo', 'keyboard', 'lamp', 'lawn_mower', 'leopard', 'lion',
    'lizard', 'lobster', 'man', 'maple_tree', 'motorcycle', 'mountain', 'mouse',
    'mushroom', 'oak_tree', 'orange', 'orchid', 'otter', 'palm_tree', 'pear',
    'pickup_truck', 'pine_tree', 'plain', 'plate', 'poppy', 'porcupine',
    'possum', 'rabbit', 'raccoon', 'ray', 'road', 'rocket', 'rose', 'sea',
    'seal', 'shark', 'shrew', 'skunk', 'skyscraper', 'snail', 'snake', 'spider',
    'squirrel', 'streetcar', 'sunflower', 'sweet_pepper', 'table', 'tank',
    'telephone', 'television', 'tiger', 'tractor', 'train', 'trout', 'tulip',
    'turtle', 'wardrobe', 'whale', 'willow_tree', 'wolf', 'woman', 'worm'
]


def evaluate_on_cifar10(model, tokenizer, device='cuda'):
    """
    Evaluate CLIP zero-shot on CIFAR-10.
    
    Args:
        model: Trained CLIP model
        tokenizer: Text tokenizer
        device: Device to run on
        
    Returns:
        accuracy: Zero-shot accuracy
    """
    import torchvision
    from torchvision import transforms
    
    # Load CIFAR-10 test set
    transform = transforms.Compose([
        transforms.Resize(224),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.48145466, 0.4578275, 0.40821073],
            std=[0.26862954, 0.26130258, 0.27577711]
        )
    ])
    
    test_dataset = torchvision.datasets.CIFAR10(
        root='./data',
        train=False,
        download=True,
        transform=transform
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=64,
        shuffle=False,
        num_workers=4
    )
    
    # Create classifier
    classifier = ZeroShotClassifier(
        model=model,
        tokenizer=tokenizer,
        class_names=CIFAR10_CLASSES,
        templates=['a photo of a {}.'],
        device=device
    )
    
    # Evaluate
    results = classifier.evaluate(test_loader)
    
    print(f"\n📊 CIFAR-10 Zero-Shot Results:")
    print(f"   Top-1 Accuracy: {results['accuracy']:.2%}")
    print(f"   Top-5 Accuracy: {results['top5_accuracy']:.2%}")
    
    return results['accuracy']


# ==================== TESTING ====================
if __name__ == "__main__":
    print("Testing Zero-Shot Classifier...")
    
    # This would require a tokenizer, so we just test the structure
    print("✅ Module loaded successfully")
    print(f"✅ CIFAR-10 classes: {CIFAR10_CLASSES}")
    print(f"✅ Number of ImageNet templates: {len(get_imagenet_templates())}")

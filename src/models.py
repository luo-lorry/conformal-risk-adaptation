import torch
import torch.nn as nn
from torchvision.models import resnet50, ResNet50_Weights

class DifficultyPredictor(nn.Module):
    def __init__(self, embedding_size=4):
        super().__init__()
        # Load a pre-trained ResNet50 model
        self.model = resnet50(weights=ResNet50_Weights.DEFAULT)

        # Modify the first convolutional layer to accept 4 input channels
        # (3 for image, 1 for prediction map)
        old_conv1 = self.model.conv1
        self.model.conv1 = nn.Conv2d(
            4, old_conv1.out_channels,
            kernel_size=old_conv1.kernel_size,
            stride=old_conv1.stride,
            padding=old_conv1.padding,
            bias=False
        )

        # Store the original fully connected layer's input features
        old_fc_in_features = self.model.fc.in_features

        # Embedding layer to reduce dimensionality
        self.embedding_layer = nn.Linear(old_fc_in_features, embedding_size)
        self.relu = nn.ReLU()

        # Output layer to predict a single value (e.g., threshold or difficulty score)
        self.out_layer = nn.Linear(embedding_size, 1)

        # Flag to control whether to return the embedding or the final output
        self.return_embedding = False

        # Initialize the bias of the final fc layer to a small positive value
        # to prevent initial predictions from being too low (e.g., for tau=0 local optima)
        nn.init.constant_(self.out_layer.bias, 0.1)

    def set_return_embedding(self, flag):
        """Set a flag to control the return value of the forward pass."""
        self.return_embedding = flag

    def forward(self, x):
        """
        Forward pass through the model.
        Args:
            x (torch.Tensor): Input tensor, typically (batch_size, 4, H, W)
                              where 4 channels are (image_channels + 1 prediction channel).
        Returns:
            torch.Tensor: If `return_embedding` is False, returns the final scalar prediction (batch_size, 1).
                          If `return_embedding` is True, returns a tuple: (scalar_prediction, embedding).
        """
        # Pass through ResNet's initial layers
        x = self.model.conv1(x)
        x = self.model.bn1(x)
        x = self.model.relu(x)
        x = self.model.maxpool(x) 
        
        # Pass through ResNet's blocks
        x = self.model.layer1(x)
        x = self.model.layer2(x)
        x = self.model.layer3(x)
        features = self.model.layer4(x)
        
        # Global average pooling
        features = self.model.avgpool(features)
        features = torch.flatten(features, 1)

        # Embedding layer
        embedding = self.relu(self.embedding_layer(features))

        # Final output layer
        out = self.out_layer(embedding)

        if self.return_embedding:
            return out.view(out.size(0), 1), embedding
        else:
            return out.view(out.size(0), 1)
import torch
import torch.nn.parallel
import torch.utils.data
from torch.autograd import Variable
import numpy as np
from heatmap.resnet2d import ResNet, BasicBlock, Bottleneck
import timm
import torch.nn as nn
import torch.nn.functional as F
import warnings

# Disable weights_only warning
warnings.filterwarnings('ignore', category=UserWarning, message='.*weights_only.*')


class STN3d(nn.Module):
    """
    3D Spatial Transformer Network to align the input point cloud.
    """

    def __init__(self, channel):
        super(STN3d, self).__init__()
        self.conv1 = torch.nn.Conv1d(channel, 64, 1)
        self.conv2 = torch.nn.Conv1d(64, 128, 1)
        self.conv3 = torch.nn.Conv1d(128, 1024, 1)
        self.fc1 = nn.Linear(1024, 512)
        self.fc2 = nn.Linear(512, 256)
        self.fc3 = nn.Linear(256, 9)
        self.relu = nn.ReLU()

        self.bn1 = nn.BatchNorm1d(64)
        self.bn2 = nn.BatchNorm1d(128)
        self.bn3 = nn.BatchNorm1d(1024)
        self.bn4 = nn.BatchNorm1d(512)
        self.bn5 = nn.BatchNorm1d(256)

    def forward(self, x):
        batchsize = x.size()[0]
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        x = F.relu(self.bn3(self.conv3(x)))
        x = torch.max(x, 2, keepdim=True)[0]
        x = x.view(-1, 1024)

        x = F.relu(self.bn4(self.fc1(x)))
        x = F.relu(self.bn5(self.fc2(x)))
        x = self.fc3(x)

        iden = Variable(torch.from_numpy(np.array([1, 0, 0, 0, 1, 0, 0, 0, 1]).astype(np.float32))).view(1, 9).repeat(
            batchsize, 1).to(x.device)

        x = x + iden
        x = x.view(-1, 3, 3)
        return x


class STNkd(nn.Module):
    """
    K-dimensional Spatial Transformer Network to align the features.
    """

    def __init__(self, k=64):
        super(STNkd, self).__init__()
        self.conv1 = torch.nn.Conv1d(k, 64, 1)
        self.conv2 = torch.nn.Conv1d(64, 128, 1)
        self.conv3 = torch.nn.Conv1d(128, 1024, 1)
        self.fc1 = nn.Linear(1024, 512)
        self.fc2 = nn.Linear(512, 256)
        self.fc3 = nn.Linear(256, k * k)
        self.relu = nn.ReLU()

        self.bn1 = nn.BatchNorm1d(64)
        self.bn2 = nn.BatchNorm1d(128)
        self.bn3 = nn.BatchNorm1d(1024)
        self.bn4 = nn.BatchNorm1d(512)
        self.bn5 = nn.BatchNorm1d(256)

        self.k = k

    def forward(self, x):
        batchsize = x.size()[0]
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        x = F.relu(self.bn3(self.conv3(x)))
        x = torch.max(x, 2, keepdim=True)[0]
        x = x.view(-1, 1024)

        x = F.relu(self.bn4(self.fc1(x)))
        x = F.relu(self.bn5(self.fc2(x)))
        x = self.fc3(x)

        iden = Variable(torch.from_numpy(np.eye(self.k).flatten().astype(np.float32))).view(1, self.k * self.k).repeat(
            batchsize, 1).to(x.device)

        x = x + iden
        x = x.view(-1, self.k, self.k)
        return x


class PointNetEncoder(nn.Module):
    """
    Core PointNet encoder for feature extraction.
    """

    def __init__(self, global_feat=True, feature_transform=True, channel=5):
        super(PointNetEncoder, self).__init__()
        self.stn = STN3d(channel)
        self.conv1 = torch.nn.Conv1d(channel, 64, 1)
        self.conv2 = torch.nn.Conv1d(64, 128, 1)
        self.conv3 = torch.nn.Conv1d(128, 1024, 1)
        self.bn1 = nn.BatchNorm1d(64)
        self.bn2 = nn.BatchNorm1d(128)
        self.bn3 = nn.BatchNorm1d(1024)
        self.global_feat = global_feat
        self.feature_transform = feature_transform
        if self.feature_transform:
            self.fstn = STNkd(k=64)

    def forward(self, x):
        x = x.transpose(2, 1)
        B, D, N = x.size()
        trans = self.stn(x)
        x = x.transpose(2, 1)
        feature = x[:, :, 3:]
        x = x[:, :, :3]
        x = torch.bmm(x, trans)
        x = torch.cat([x, feature], dim=2)
        x = x.transpose(2, 1)
        x = F.relu(self.bn1(self.conv1(x)))

        if self.feature_transform:
            trans_feat = self.fstn(x)
            x = x.transpose(2, 1)
            x = torch.bmm(x, trans_feat)
            x = x.transpose(2, 1)
        else:
            trans_feat = None

        pointfeat = x
        x = F.relu(self.bn2(self.conv2(x)))
        x = self.bn3(self.conv3(x))
        x = torch.max(x, 2, keepdim=True)[0]

        x = x.view(-1, 1024)

        return x


class PointNetLSTM(nn.Module):
    """
    PointNet + LSTM temporal encoder.
    """

    def __init__(
            self,
            num_classes=None,  # Optional parameter
            use_cls_token=True,
            lstm_hidden_size=1024,
            lstm_num_layers=3,
            lstm_dropout=0.1,
            lstm_bidirectional=False,
            cls_num_heads=8,
            cls_dropout=0.1,
            fc_hidden_dims=[512, 256],
            fc_dropout=0.4,
            pointnet_channel=5
    ):
        """
        Args:
            num_classes: Number of classification categories (None omits the classification head).
            use_cls_token: Whether to use CLS token aggregation.
            lstm_hidden_size: Hidden dimension of the LSTM.
            lstm_num_layers: Number of LSTM layers.
            lstm_dropout: LSTM dropout rate (effective only if num_layers > 1).
            lstm_bidirectional: Whether to use bidirectional LSTM.
            cls_num_heads: Number of attention heads for CLS attention.
            cls_dropout: Dropout rate for CLS attention.
            fc_hidden_dims: List of hidden dimensions for the classification head.
            fc_dropout: Dropout rate for the classification head.
            pointnet_channel: Input channels for PointNet (xyz + features).
        """
        super(PointNetLSTM, self).__init__()

        self.use_cls_token = use_cls_token
        self.lstm_hidden_size = lstm_hidden_size
        self.lstm_bidirectional = lstm_bidirectional
        self.num_classes = num_classes  # Retained for property checks

        # PointNet feature extractor
        self.feat = PointNetEncoder(
            global_feat=True,
            feature_transform=True,
            channel=pointnet_channel
        )

        # LSTM temporal encoder
        self.rnn = nn.LSTM(
            input_size=1024,  # PointNet output is fixed at 1024 dimensions
            hidden_size=lstm_hidden_size,
            num_layers=lstm_num_layers,
            batch_first=True,
            dropout=lstm_dropout if lstm_num_layers > 1 else 0,
            bidirectional=lstm_bidirectional
        )

        # Calculate LSTM output dimensions
        lstm_output_size = lstm_hidden_size * (2 if lstm_bidirectional else 1)
        self.lstm_output_size = lstm_output_size  # Retained for external access

        # CLS token module (Optional)
        if self.use_cls_token:
            self.cls_token = nn.Parameter(torch.randn(1, 1, lstm_output_size))
            self.cls_attention = nn.MultiheadAttention(
                embed_dim=lstm_output_size,
                num_heads=cls_num_heads,
                dropout=cls_dropout,
                batch_first=True
            )
            self.cls_norm = nn.LayerNorm(lstm_output_size)

        # Build classifier only if num_classes is specified
        if num_classes is not None:
            self.classifier = self._build_classifier(
                input_dim=lstm_output_size,
                hidden_dims=fc_hidden_dims,
                num_classes=num_classes,
                dropout=fc_dropout
            )
        else:
            self.classifier = None

    def _build_classifier(self, input_dim, hidden_dims, num_classes, dropout):
        """Dynamically builds the classification head."""
        layers = []
        prev_dim = input_dim

        for i, hidden_dim in enumerate(hidden_dims):
            layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.BatchNorm1d(hidden_dim),
                nn.ReLU(),
                nn.Dropout(p=dropout if i < len(hidden_dims) - 1 else dropout * 0.75)
            ])
            prev_dim = hidden_dim

        # Final classification layer
        layers.append(nn.Linear(prev_dim, num_classes))

        return nn.Sequential(*layers)

    def encode(self, x):
        """
        Extracts only temporal features without classification.
        Useful for mapping layer integrations in Phase 1.

        Args:
            x: [B, T, N, F] - Batch, Time, Points, Features
        Returns:
            [B, T, lstm_output_size] Temporal feature sequence
        """
        B, T, N, F = x.shape

        # 1. PointNet feature extraction (frame-by-frame)
        x = x.reshape(-1, N, F)  # [B*T, N, F]
        x = self.feat(x)  # [B*T, 1024]
        x = x.reshape(B, T, -1)  # [B, T, 1024]

        # 2. LSTM temporal encoding
        x, (hn, cn) = self.rnn(x)  # [B, T, lstm_output_size]

        # Return full temporal features without CLS aggregation
        # Allows the mapping layer to handle sequence processing
        return x  # [B, T, lstm_output_size]

    def extract_features(self, x, return_sequence=False):
        """
        Extracts features (preserves original logic).

        Args:
            x: [B, T, N, F] - Batch, Time, Points, Features
            return_sequence: Whether to return temporal features.
        Returns:
            If return_sequence=False: [B, lstm_output_size] Global features
            If return_sequence=True: [B, T(+1), lstm_output_size] Temporal features
        """
        B, T, N, F = x.shape

        # 1. PointNet feature extraction (frame-by-frame)
        x = x.reshape(-1, N, F)  # [B*T, N, F]
        x = self.feat(x)  # [B*T, 1024]
        x = x.reshape(B, T, -1)  # [B, T, 1024]

        # 2. LSTM temporal encoding
        x, (hn, cn) = self.rnn(x)  # [B, T, lstm_output_size]

        # 3. CLS token aggregation (Optional)
        if self.use_cls_token:
            _, T, D = x.shape

            # Expand CLS token to match batch size
            cls_tokens = self.cls_token.expand(B, -1, -1)  # [B, 1, D]

            # Prepend CLS token to sequence
            x_with_cls = torch.cat([cls_tokens, x], dim=1)  # [B, T+1, D]

            # Self-attention: CLS acts as query, sequence as key/value
            cls_output, _ = self.cls_attention(
                query=cls_tokens,
                key=x_with_cls,
                value=x_with_cls
            )

            # Residual + Norm
            cls_output = self.cls_norm(cls_tokens + cls_output)  # [B, 1, D]

            if return_sequence:
                return torch.cat([cls_output, x], dim=1)  # [B, T+1, D]
            else:
                return cls_output.squeeze(1)  # [B, D]
        else:
            # Pooling strategy when CLS token is omitted
            if return_sequence:
                return x  # [B, T, D]
            else:
                return torch.max(x, 1)[0]  # [B, D] - Max pooling

    def forward(self, x):
        """
        Classification forward pass.
        Can only be called if a classification head exists.
        """
        if self.classifier is None:
            raise RuntimeError(
                "Classifier not initialized. "
                "Set num_classes when creating the model or use encode() method instead."
            )

        x = self.extract_features(x, return_sequence=False)  # [B, lstm_output_size]
        x = self.classifier(x)  # [B, num_classes]
        return x
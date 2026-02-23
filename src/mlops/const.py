from typing import Final

# Terraform Applyで作成したAWSリソースの値を設定する
MODEL_S3_BUCKET: Final = "mlops-terraform-tfstate-ko02"
FEATURE_S3_BUCKET: Final = "mlops-feature-store-20260223040139559900000003"
GLUE_DATABASE: Final = "mlops_db"
FEATURE_DYNAMODB_TABLE: Final = "mlops-impression-feature"
MODEL_REGISTRY_DYNAMODB_TABLE: Final = "mlops-model-registry"
PUBLIC_SUBNET_1A: Final = "subnet-0219ac1a7088ada99"
TRAIN_SECURITY_GROUP: Final = "sg-00d60a69d4789a99a"

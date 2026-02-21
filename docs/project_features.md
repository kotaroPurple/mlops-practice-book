# プロジェクト機能一覧（実践MLOps）

このリポジトリは、CTR（クリック率）予測を題材にした MLOps システムの実装例です。  
学習・推論・特徴量管理・評価・モデル登録・インフラ構築までを一通り含みます。

## 1. モデルトレーニング機能

- エントリポイント: `src/train.py`
- 主な処理:
  - Athena から学習データ取得（`src/mlops/data_loader/from_athena.py`）
  - スキーマ検証（`src/mlops/data_validator/`）
  - 前処理・特徴量生成（`src/mlops/model/preprocess.py`）
  - 学習（SGD / LightGBM, `src/mlops/model/model_config.py`）
  - 評価（Metrics, ROC-AUC, Calibration Curve, Histogram）
  - 既存モデル比較で更新可否判定
  - Artifact を S3 保存、モデル情報を DynamoDB 登録

## 2. 特徴量ストア機能（Offline / Online）

- エントリポイント: `src/feature_extraction.py`
- Offline Feature Store:
  - 生成特徴量を S3 に保存（Athena から参照可能）
- Online Feature Store:
  - 最新ユーザー特徴量を DynamoDB に保存（TTL つき）
- 学習用特徴量とオンライン推論用特徴量を分離して管理

## 3. 推論 API 機能

- エントリポイント: `src/predictor.py`
- フレームワーク: FastAPI
- エンドポイント:
  - `POST /predict`
  - `GET /healthcheck`
- 主な処理:
  - モデルレジストリから最新モデルバージョンを解決
  - S3 からモデルをロード
  - DynamoDB からオンライン特徴量を取得
  - リクエスト特徴量と結合して推論
  - 推論ログ出力

## 4. モデル管理・実験管理機能

- モデルレジストリ:
  - DynamoDB にバージョン・メタデータ・評価指標を登録
- Artifact 管理:
  - 学習ログ、メタデータ、学習済みモデル、評価グラフを保存
- 継続学習:
  - 既存モデルより改善した場合のみ新バージョン登録

## 5. AWS 連携機能

- `src/mlops/aws/controller.py` に集約
- 対応サービス:
  - S3（モデル・データ・Artifact 保存）
  - DynamoDB（モデルレジストリ・オンライン特徴量）
  - ECS/Fargate（学習タスク実行）
  - Athena/Glue（データ抽出・テーブル参照）

## 6. インフラ構築機能（Terraform）

- ディレクトリ: `terraform/`
- 代表的な構成:
  - ネットワーク、ECS、ALB、S3、DynamoDB、Athena、Glue、Step Functions、CloudWatch
- IaC で再現可能な MLOps 実行基盤を構築

## 7. 開発支援・品質管理機能

- 実行コマンド: `Makefile`
  - `make test`, `make train`, `make feature`, `make up` など
- 静的解析/型検査:
  - Ruff, mypy（`pyproject.toml`）
- テスト:
  - pytest（`tests/`）
- ローカル API 起動:
  - `compose.yml`

## 8. 追加の学習素材

- `notebook/model_creation.ipynb`
- `notebook/monitoring.ipynb`
- 書籍に合わせた検証・可視化用途で利用可能

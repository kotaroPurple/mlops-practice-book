# 学習ロードマップ（このプロジェクトで何を学ぶか）

この資料は「このプロジェクトを使って何を学べるか」と「学ぶために必要なこと」を整理したものです。

## 1. 先に身につける前提知識

- Python 基礎:
  - `pandas`, `scikit-learn`, API 実装（FastAPI）
- SQL 基礎:
  - `SELECT`, `WHERE`, 期間条件、集計
- AWS 基礎:
  - S3, DynamoDB, ECS, Athena, Glue の役割
- IaC 基礎:
  - Terraform の `plan/apply/destroy`
- MLOps 基礎概念:
  - 学習・評価・配備・監視・継続学習のライフサイクル

## 2. 学習ステップ（推奨順）

### Step 1: ローカル開発環境を整える

- 参照:
  - `README.md`
  - `pyproject.toml`
- やること:
  - Python 3.12 / uv / Docker / Terraform / AWS CLI を準備
  - `make help` で利用可能コマンドを確認

### Step 2: 学習パイプラインを理解する

- 参照:
  - `src/train.py`
  - `src/mlops/model/preprocess.py`
  - `src/mlops/model/model_config.py`
- 観点:
  - データ抽出 -> 検証 -> 特徴量生成 -> 学習 -> 評価 -> 保存
  - モデル更新判定（ベースライン比較）

### Step 3: 特徴量ストア連携を理解する

- 参照:
  - `src/feature_extraction.py`
  - `src/mlops/aws/controller.py`
- 観点:
  - Offline（S3）と Online（DynamoDB）の役割分担
  - 推論時に必要な最小特徴量をどう管理するか

### Step 4: 推論 API を動かす

- 参照:
  - `src/predictor.py`
  - `compose.yml`
- やること:
  - `make up` で API 起動
  - `make healthcheck` / `make predict` で動作確認
- 観点:
  - モデルのロード方法
  - オンライン特徴量の結合処理

### Step 5: 品質管理とテストを実践する

- 参照:
  - `tests/`
  - `pyproject.toml`
- やること:
  - `make test`
  - `make lint`
  - `make mypy`
- 観点:
  - MLOps での回帰防止と安全な変更

### Step 6: インフラと運用自動化を学ぶ

- 参照:
  - `terraform/`
  - `.github/workflows/`
- 観点:
  - 学習・推論の実行基盤を IaC で構築する考え方
  - GitHub Actions での自動化の入口

## 3. 実践のための最小ハンズオン

1. `make test` でテスト実行
2. `make train` で学習パイプライン実行
3. `make feature` で特徴量抽出実行
4. `make up` + `make predict` で推論 API 動作確認

## 4. つまずきやすいポイント

- AWS リソース名や ID は固定値ではない:
  - `src/mlops/const.py` の値を環境に合わせて設定が必要
- 学習・推論は AWS サービス依存がある:
  - ローカルだけで完結しない処理がある
- データ期間と分割設定で評価値が変わる:
  - `train_interval_days`, `lookback_days`, `test_valid_ratio` を理解する

## 5. このプロジェクトで到達できる状態

- MLOps パイプラインをコードで説明できる
- モデル登録とバージョン管理の設計意図を説明できる
- Online Feature Store を使った推論 API を実装・運用できる
- IaC とテストを含む、実運用に近い ML システム構成を理解できる

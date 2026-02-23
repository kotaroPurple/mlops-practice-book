# data ディレクトリ由来の想定 ER 図

`data` 配下の CSV（`impression_log.csv`, `view_log.csv`, `mst_item.csv`, `test.csv`）から、  
アプリで扱っている構造をもとに推定した ER 図です。

```mermaid
erDiagram
    USER {
        int user_id PK
    }

    IMPRESSION_LOG {
        string impression_id PK
        datetime logged_at
        int user_id FK
        int app_code
        string os_version
        int is_4G
        int is_click
    }

    VIEW_LOG {
        datetime logged_at
        string device_type
        int session_id
        int user_id FK
        int item_id FK
    }

    MST_ITEM {
        int item_id PK
        int item_price
        int category_1
        int category_2
        int category_3
        int product_type
    }

    TEST_REQUEST {
        string impression_id PK
        datetime logged_at
        int user_id FK
        int app_code
        string os_version
        int is_4G
    }

    USER ||--o{ IMPRESSION_LOG : "user_id"
    USER ||--o{ VIEW_LOG : "user_id"
    USER ||--o{ TEST_REQUEST : "user_id"
    MST_ITEM ||--o{ VIEW_LOG : "item_id"
```

## 補足

- `USER` テーブルは CSV には存在しませんが、`user_id` の参照元として論理的に想定しています。
- `TEST_REQUEST` は学習用テーブルではなく、推論リクエスト用データ（`is_click` なし）として切り出しています。
- `VIEW_LOG.session_id` は重複が多く、単独主キーではない前提です。
- `IMPRESSION_LOG` と `VIEW_LOG` は直接の外部キー関係はなく、主に `user_id` と時刻で特徴量生成時に結合されます。

# AI Scene Detector

Windows と NVIDIA GPU を前提にした、動画シーン検出アプリです。

FastAPI、SQLite、SQLAlchemy、Alembic、PyTorch CUDA、OpenCLIP、OpenCV、ffmpeg / ffprobe を使います。動画本体、特徴量、モデル、検出結果、出力、ログは `data/` 配下に保存します。SQLiteには大きなバイナリを保存せず、メタデータと storage root からの相対パスだけを保存します。

## 現在できること

- 学習動画の登録
- SHA256による重複動画判定
- ffmpeg / ffprobe の存在確認
- OpenCVで読めない動画の状態分離
- OpenCLIP / PyTorch CUDA による特徴量抽出
- 特徴量ファイルの保存とキャッシュ用メタデータ管理
- モデル作成、モデルバージョン生成、有効バージョン管理
- 検出対象動画のアップロード
- モデルを使ったフレーム単位の推論
- timeline JSON保存
- シーン区間生成
- ffmpegによるシーン区間の切り出し
- サムネイルと軽量プレビュー生成
- 検出シーンへのフィードバック記録
- ジョブ管理、進捗確認、キャンセル要求
- Web UIからの一連操作

## 前提環境

- Windows
- Python 3.12 以上
- NVIDIA GPU
- CUDA対応PyTorch
- ffmpeg / ffprobe
- OpenCVで読み取り可能な動画

GPUなしのCPU fallbackは優先していません。特徴量抽出、モデル生成、検出ではCUDAが使えない場合に明確なエラーになります。

## セットアップ

初回セットアップ:

```bat
setup.bat
```

起動:

```bat
run.bat
```

`setup.bat` は仮想環境を作成し、依存関係をインストールし、`data/` を準備して、Alembic migration を適用します。`run.bat` も起動前に未適用の migration を適用します。

起動後:

```text
http://127.0.0.1:8000/
```

## .env

通常は `.env` なしでも起動できます。設定を変えたい場合は `.env.example` をコピーして `.env` を作成してください。

```bat
copy .env.example .env
```

代表的な設定:

```text
AISD_FFMPEG_PATH=C:\ProgramData\chocolatey\bin\ffmpeg.exe
AISD_FFPROBE_PATH=C:\ProgramData\chocolatey\bin\ffprobe.exe
AISD_STORAGE_ROOT=data
AISD_DEFAULT_FRAME_INTERVAL_SEC=1.0
AISD_DEFAULT_DETECTION_BATCH_SIZE=256
AISD_OPENCLIP_MODEL_NAME=ViT-B-32
AISD_OPENCLIP_PRETRAINED=laion2b_s34b_b79k
AISD_REQUEST_LOG_ENABLED=true
AISD_FRAME_EXTRACTOR=auto
AISD_EXPORT_VIDEO_ENCODER=auto
AISD_DETECTION_FEATURE_CACHE_ENABLED=true
AISD_FEATURE_CHUNK_FRAMES=1024
```

## Python と PyTorch

`setup.bat` は Python 3.12 以上を要求します。`py -3.12` 固定ではなく、3.12以上のPythonを探します。

標準では CUDA 対応 PyTorch を次のindexからインストールします。

```text
https://download.pytorch.org/whl/cu128
```

必要に応じて変更できます。

```bat
set AISD_PYTORCH_INDEX_URL=https://download.pytorch.org/whl/cu128
setup.bat
```

GPU診断だけ行いたい場合は、PyTorchのインストールをスキップできます。

```bat
set AISD_SKIP_TORCH_INSTALL=1
setup.bat
```

## マイグレーション

通常は `setup.bat` または `run.bat` が自動で実行します。

手動で適用する場合:

```bat
python -m app.db.migrate
```

スキーマ変更なしで開発用ディレクトリだけ初期化する場合:

```bat
python -m app.db.init_db
```

`Base.metadata.create_all()` には依存していません。DBスキーマは Alembic migration で管理します。既存DBを破壊しない方針で、追加カラムや追加テーブルは migration で反映します。

## 自動テスト

軽量テストはGPU、ffmpeg、OpenCLIPモデル本体に依存しない範囲で実行できます。

```bat
python -m pytest
```

特定ファイルだけ実行する場合:

```bat
python -m pytest tests\test_storage_service.py
```

`gpu` と `ffmpeg` marker は重い実機テスト用に予約しています。通常の短時間テストでは使いません。

現在の軽量テスト範囲:

- StorageService のパス安全化
- SettingsService の保存とvalidation
- GpuService のmock CUDA検出、CUDA必須エラー、GPU API envelope
- VideoToolsService のmock ffmpeg/ffprobe検出、設定パス優先、System API envelope
- VideoService の相対パス保存、SHA256重複判定、OpenCV unreadable警告、簡易content sniffing
- FeatureService のOpenCV unreadable / non-ready動画の抽出拒否
- Feature bulk APIの複数ジョブ作成と動画別validation failure
- JobService の状態遷移、checkpoint、ログ
- ModelService の学習ジョブ作成、入力validation、二重起動防止
- ExportService の出力ジョブ作成、対象segment validation、queued export作成
- シーン区間生成のthreshold、gap結合、padding、最大長分割
- API envelope、request_id、ValidationError形式
- Feature一覧APIのmetadataレスポンスとvideo_id絞り込み
- Feedback APIの作成、一覧取得、label validation、segment所属チェック

GitHub Actionsでは `.github/workflows/tests.yml` が `requirements-ci.txt` を使って軽量テストを実行します。CIではCUDA、OpenCLIPモデル本体、ffmpegを使うテストは実行しません。空SQLite DBに対する Alembic migration smoke test も実行します。

Actionsは `app/`、`tests/`、`migrations/`、依存関係、起動bat、workflow自身など、テストに影響する差分がある場合だけ自動実行します。READMEやdocsだけの変更では走りません。必要な場合はActions画面から手動実行できます。

## 動作確認API

ヘルスチェック:

```text
http://127.0.0.1:8000/api/v1/health
```

GPU:

```text
http://127.0.0.1:8000/api/v1/gpu
```

ffmpeg / ffprobe:

```text
http://127.0.0.1:8000/api/v1/system/video-tools
```

## Windowsで確認済みの状態

これまでにWindows環境で次の流れを確認済みです。

- CUDA利用可能
- GPU: NVIDIA GeForce RTX 5080
- PyTorch: `2.11.0+cu128`
- CUDA runtime: `12.8`
- ffmpeg / ffprobe 検出成功
- 学習動画アップロード成功
- OpenCLIP特徴量抽出ジョブ成功
- モデル作成と `v1` 生成成功
- 対象動画の検出ジョブ成功
- シーン区間生成成功
- `copy` mode のExportジョブ成功
- `data\outputs\exports\...` にmp4出力成功

Preview/ThumbnailはExport機能に後から追加したため、既存Exportには自動では付きません。確認する場合は、最新コードでmigration適用後にExportを再実行してください。

```powershell
Invoke-RestMethod -Method Post `
  -Uri "http://127.0.0.1:8000/api/v1/exports" `
  -ContentType "application/json" `
  -Body '{"detection_id":3,"mode":"copy"}'
```

ジョブ完了後:

```powershell
curl.exe "http://127.0.0.1:8000/api/v1/exports"
dir data\outputs\exports /s
dir data\thumbnails /s
dir data\previews /s
```

`thumbnail_url` と `preview_url` が返っていれば、ブラウザUIからも確認できます。

## Windows最終確認チェックリスト

リリース前や大きめの変更後は、次の順で確認します。

### 1. 起動前

```powershell
python --version
python -m pytest
python -m app.db.migrate
```

- Python 3.12以上である
- 軽量テストが通る
- migrationが成功する
- 既存DBがある場合もデータを消さずに起動できる

### 2. システム状態

```powershell
curl.exe "http://127.0.0.1:8000/api/v1/health"
curl.exe "http://127.0.0.1:8000/api/v1/gpu"
curl.exe "http://127.0.0.1:8000/api/v1/system/video-tools"
```

- DBが `ok`
- CUDAが `cuda_available:true`
- ffmpeg / ffprobe が両方 `available:true`

### 3. 基本フロー

- `学習` タブで positive 動画を登録する
- 必要に応じて negative 動画も登録する
- 特徴量生成ジョブが `succeeded` になる
- `モデル` タブでモデルを作成する
- モデル学習ジョブが `succeeded` になり、active versionが付く
- `検出` タブで対象動画を検出する
- タイムラインとシーン区間が表示される
- シーン一覧で `正しい` / `誤検出` / `無視` を登録できる
- `出力` タブでExportを実行する
- `data\outputs\exports`、`data\thumbnails`、`data\previews` にファイルができる

### 4. 失敗系

- ffmpeg / ffprobe のパスが間違っている場合に統一エラー形式で返る
- CUDA無効または利用不可の場合に特徴量抽出・検出が明確に失敗する
- OpenCVで読めない動画が `WARNING_OPENCV_UNREADABLE` になり、特徴量抽出対象にならない
- ジョブキャンセル要求後、安全な境界で `cancelled` になる
- `failed` / `cancelled` ジョブを再試行できる

### 5. 長時間動画

- 長めの動画で全フレームをメモリに保持せず処理できる
- ジョブ進捗、ログ、キャンセルが確認できる
- GPUメモリ不足時にジョブが失敗し、ログに理由が残る

## Web UIでの使い方

ブラウザで開きます。

```text
http://127.0.0.1:8000/
```

基本の流れ:

1. `学習` タブで学習動画を選ぶ
2. `positive` または `negative` を選んで登録する
3. 学習動画一覧で `選択して区間指定・特徴量生成` を押し、選択中の学習動画を確認する
4. 必要ならプレビューを見ながらpositive / negativeの学習区間を指定する（区間がなければ動画全体が対象）
6. 特徴量を生成する
5. `モデル` タブでモデルを作成する
7. モデルを学習する
8. モデル一覧の `検出に使う` で使用モデルを選ぶ
9. `検出` タブで対象動画を選んで検出する
10. 判断用サムネイル付きでシーン区間を確認する
11. `フィードバック` タブまたはシーン一覧から正しい/誤検出/無視を記録する
12. `出力` タブでExportを実行する
13. サムネイル、プレビュー、出力動画を確認する

画面は `学習`、`モデル`、`検出`、`フィードバック`、`出力`、`ジョブ`、`ストレージ`、`設定` のタブに分かれています。`http://127.0.0.1:8000/#detection` のようにhash付きURLで特定タブを直接開けます。

UIはローカル開発用です。長時間動画ではジョブ完了まで時間がかかるため、ジョブ状態を確認しながら待ってください。

`学習` タブでは複数の動画ファイルを同時に選択して登録できます。UIは並列数を抑えてアップロードし、全体の進捗を表示します。登録後は `未生成の特徴量を一括生成` で、現在の学習区間に対応する成功済みFeatureがない学習動画の特徴量生成ジョブをまとめて作成できます。個別に実行したい場合は、一覧から動画を選んで `特徴量を生成` を押します。

学習動画を選択するとプレビューと学習区間エディタが表示されます。区間はpositive / negativeを複数登録でき、同じ動画の中に両方置けます。区間が1つもない場合は従来通り動画全体を学習に使います。区間がある場合は指定区間だけを使い、未指定部分は無視します。区間同士は重ねられません。区間を変更すると、そのラベルの既存特徴量は古いものとして扱われ、特徴量の再生成が必要です。

## PowerShellの注意

PowerShellでは `curl` が `Invoke-WebRequest` の別名になるため、curl形式で送る場合は `curl.exe` を使ってください。

OK:

```powershell
curl.exe -F file=@C:\videos\sample.mp4 http://127.0.0.1:8000/api/v1/health
```

JSONを送る場合は `Invoke-RestMethod` が扱いやすいです。

```powershell
Invoke-RestMethod -Method Post `
  -Uri "http://127.0.0.1:8000/api/v1/models" `
  -ContentType "application/json" `
  -Body '{"name":"sample-model","description":"first model"}'
```

Markdownのリンク表記 `[http://...](http://...)` はコマンドに貼らないでください。URLはそのまま貼ります。

## APIでの使い方

### 1. 学習動画の登録

```powershell
curl.exe -F label_type=positive -F file=@C:\videos\sample.mp4 http://127.0.0.1:8000/api/v1/training/videos
```

`label_type` は `positive` または `negative` です。

同じ動画を同じラベルで再登録した場合は、新規保存せず、既存動画のメタデータを `duplicated: true` 付きで返します（既存ファイルが消えている場合は再アップロードで復旧します）。重複判定にはSHA256を使います。同じ動画を反対のラベルで登録しようとすると409エラーになります。

学習動画内のシーン区間を指定する場合:

```powershell
Invoke-RestMethod -Method Post `
  -Uri "http://127.0.0.1:8000/api/v1/training/videos/1/segments" `
  -ContentType "application/json" `
  -Body '{"label_type":"positive","start_sec":12.5,"end_sec":20.0,"memo":"target scene"}'
curl.exe "http://127.0.0.1:8000/api/v1/training/videos/1/segments"
```

区間は `[start_sec, end_sec)` として扱います。positive区間とnegative区間を含め、区間同士は重ねられません。区間がなければ動画全体が対象です。区間がある場合は指定区間だけが対象で、positive / negativeごとに別々の特徴量が生成されます。

### 2. 特徴量抽出

登録済み学習動画からOpenCLIP特徴量を生成します。特徴量ファイルは `data/features/` 配下に保存され、DBにはメタデータのみ保存されます。

```powershell
Invoke-RestMethod -Method Post `
  -Uri "http://127.0.0.1:8000/api/v1/training/videos/1/features" `
  -ContentType "application/json" `
  -Body '{"frame_interval_sec":1.0,"batch_size":16}'
```

返ってきた `data.id` がジョブIDです。

生成済み特徴量の確認:

```powershell
curl.exe "http://127.0.0.1:8000/api/v1/training/features"
curl.exe "http://127.0.0.1:8000/api/v1/training/features?video_id=1"
```

Web UIでは、`学習` タブの学習動画一覧に最新FeatureのID、status、フレーム数、保存先が表示されます。
`モデル` タブの `学習材料を確認` では、モデル学習に使えるpositive/negative特徴量数とフレーム数を確認できます。

複数の学習動画に対して特徴量生成ジョブをまとめて作る場合:

```powershell
Invoke-RestMethod -Method Post `
  -Uri "http://127.0.0.1:8000/api/v1/training/features/bulk" `
  -ContentType "application/json" `
  -Body '{"video_ids":[1,2,3],"frame_interval_sec":1.0,"batch_size":16}'
```

レスポンスには対象の `requested_video_ids`、作成できた `jobs` と、動画ごとの `failures` が含まれます。OpenCVで読めない動画やREADYでない動画はジョブを作らずfailureとして返します。

学習動画・特徴量の一覧は `limit`（最大500）と `offset` でページングできます。学習材料の集計は一覧の先頭ページではなく、全件を対象にサーバー側で集計する `GET /api/v1/training/readiness` を使います。特徴量が未生成の学習動画を全件まとめて生成する場合は `POST /api/v1/training/features/bulk-missing` を使います。

```powershell
curl.exe "http://127.0.0.1:8000/api/v1/jobs/1"
```

### 3. モデル作成

論理モデルを作成します。

```powershell
Invoke-RestMethod -Method Post `
  -Uri "http://127.0.0.1:8000/api/v1/models" `
  -ContentType "application/json" `
  -Body '{"name":"sample-model","description":"first model"}'
```

### 4. モデル学習

完了済みの学習用特徴量からモデルバージョンを作成します。モデル成果物は `data/models/` 配下に保存され、DBには相対パス、しきい値、評価指標、有効バージョンを指す値などのメタデータだけを保存します。

全ての完了済み学習用特徴量を使う場合:

```powershell
Invoke-RestMethod -Method Post `
  -Uri "http://127.0.0.1:8000/api/v1/models/1/train" `
  -ContentType "application/json" `
  -Body '{"threshold":null}'
```

使用する特徴量を明示する場合:

```powershell
Invoke-RestMethod -Method Post `
  -Uri "http://127.0.0.1:8000/api/v1/models/1/train" `
  -ContentType "application/json" `
  -Body '{"threshold":null,"feature_ids":[1]}'
```

保存済みフィードバックを再学習に含める場合:

```powershell
Invoke-RestMethod -Method Post `
  -Uri "http://127.0.0.1:8000/api/v1/models/1/train" `
  -ContentType "application/json" `
  -Body '{"threshold":null,"include_feedback":true}'
```

特定のフィードバックだけ使う場合:

```powershell
Invoke-RestMethod -Method Post `
  -Uri "http://127.0.0.1:8000/api/v1/models/1/train" `
  -ContentType "application/json" `
  -Body '{"threshold":null,"include_feedback":true,"feedback_ids":[1,2,3]}'
```

モデルバージョンは作成後に変更しません。追加学習や再学習では新しい `v2`、`v3` を作成します。

Web UIでは、`モデル一覧を更新` を押すとモデル一覧が表示されます。active versionがあるモデルには `検出に使う` ボタンが表示され、そのモデルIDが検出タブで使われます。`モデルを確認` を押すとモデルバージョン一覧が表示されます。有効バージョン以外の `ready` なバージョンには `このバージョンに戻す` ボタンが表示され、APIのrollbackを実行できます。

### モデルを育てる運用

このアプリはOpenCLIP本体をfine-tuningするのではなく、固定されたOpenCLIP特徴量を使って、目的シーンに近い特徴量の中心、しきい値、negativeとの差をモデルバージョンとして保存します。

そのため、継続的に精度を上げる場合は、既存バージョンを直接書き換えず、新しいモデルバージョンを作り続けます。

基本方針:

- 正しく拾いたいシーンを `positive` 学習動画として追加する
- 似ているが拾いたくないシーンを `negative` 学習動画として追加する
- 検出結果から正しい区間を `positive` feedback にする
- 誤検出を `negative` feedback にする
- 判断対象外は `ignore` にする
- `include_feedback:true` で再学習し、`v2`、`v3` を作る
- 新しいバージョンで検出し、良ければactiveのまま使う
- 悪化した場合はrollbackで前のreadyバージョンへ戻す

positiveだけを増やすと似たシーンを広く拾いやすくなります。誤検出を減らすには、目的シーンに近いが違う映像をnegativeとして入れることが重要です。

おすすめの進め方:

1. 少数のpositiveで最初のモデルを作る
2. 対象動画を検出する
3. 誤検出をnegative feedbackとして記録する
4. 正しい検出をpositive feedbackとして記録する
5. negative学習動画を少し追加する
6. `include_feedback:true` で再学習する
7. 同じ対象動画で検出結果を比較する
8. 良いバージョンをactiveにし、悪いバージョンは使わない

これは厳密な意味の強化学習ではありません。現在の実装では、特徴量ベースの軽量モデルを継続的にバージョン更新する運用です。

確認:

```powershell
curl.exe "http://127.0.0.1:8000/api/v1/models/1"
dir data\models\model_1\v1
```

期待されるファイル:

```text
model.npz
feature_set.json
metadata.json
```

### 5. 検出

対象動画をアップロードし、有効なモデルバージョンでフレーム単位の推論を実行します。timelineは `data/outputs/detections/` 配下にJSONとして保存されます。

```powershell
curl.exe -F model_id=1 -F frame_interval_sec=1.0 -F batch_size=16 -F file=@C:\videos\target.mp4 http://127.0.0.1:8000/api/v1/detections
```

返ってきた `data.id` がジョブIDです。

```powershell
curl.exe "http://127.0.0.1:8000/api/v1/jobs/3"
```

検出結果:

```powershell
curl.exe "http://127.0.0.1:8000/api/v1/detections/1"
```

timeline:

```powershell
curl.exe "http://127.0.0.1:8000/api/v1/detections/1/timeline"
```

Web UIでは、`検出` セクションで検出結果を選択すると、スコア曲線、threshold、生成済みシーン範囲をタイムラインとして確認できます。長いtimelineは描画時に画面幅へ間引いて表示します。

検出されたシーン区間:

```powershell
curl.exe "http://127.0.0.1:8000/api/v1/detections/1/segments"
```

シーン区間生成では、平滑化、しきい値判定、短いgapの結合、padding、最小/最大durationを適用します。既定値は設定UIまたは環境変数で上書きできます。

設定変更後に動画推論をやり直さず、保存済みtimelineからシーン区間だけ再生成できます。既存のsegment行は置き換えられます。過去のフィードバック履歴は残しますが、古いsegment IDへの参照は外します。フィードバックに保存済みの時刻範囲がある場合は、再生成後も `include_feedback:true` の再学習に利用できます。

```powershell
Invoke-RestMethod -Method Post `
  -Uri "http://127.0.0.1:8000/api/v1/detections/1/segments/regenerate" `
  -ContentType "application/json" `
  -Body '{"threshold":0.86}'
```

Web UIでは、`検出` タブで検出結果を選択すると `検出しすぎ / 少なすぎの調整` が使えます。

- 検出しすぎる場合は `拾いすぎを抑える` でthresholdを上げ、padding/gapを控えめにしてから `保存してシーン再生成` を押します。
- 検出が少なすぎる場合は `少なすぎを広げる` でthresholdを下げ、padding/gapを広げてから `保存してシーン再生成` を押します。
- 再生成は保存済みtimelineを使うため、GPU推論や特徴量抽出は再実行しません。
- thresholdは対象検出結果のtimelineに保存され、タイムラインのしきい値線にも反映されます。

```text
AISD_DEFAULT_SMOOTHING_WINDOW_SEC
AISD_DEFAULT_MERGE_GAP_SEC
AISD_DEFAULT_PADDING_SEC
AISD_DEFAULT_MIN_SEGMENT_DURATION_SEC
AISD_DEFAULT_MAX_SEGMENT_DURATION_SEC
```

### 6. 動画出力・プレビュー

検出済みシーン区間をffmpegで切り出します。既定は境界が正確な `reencode` modeです。高速に切り出したい場合は `copy` modeも選べますが、キーフレーム都合で指定区間より前から始まるなど、開始・終了位置がずれる場合があります。

Exportジョブは、切り出し動画に加えて確認用のサムネイルと軽量プレビューも生成します。通常は1回のffmpegで3出力を同時生成し、`AISD_EXPORT_VIDEO_ENCODER=auto` ではNVENCが使えれば `h264_nvenc`、使えなければ `libx264` を使います。複合出力に失敗した場合は従来の個別生成へフォールバックします。

保存先:

```text
data\outputs\exports\...
data\thumbnails\detection_<ID>\...
data\previews\detection_<ID>\...
```

全シーン区間を出力:

```powershell
Invoke-RestMethod -Method Post `
  -Uri "http://127.0.0.1:8000/api/v1/exports" `
  -ContentType "application/json" `
  -Body '{"detection_id":1}'
```

特定のシーン区間だけ出力:

```powershell
Invoke-RestMethod -Method Post `
  -Uri "http://127.0.0.1:8000/api/v1/exports" `
  -ContentType "application/json" `
  -Body '{"detection_id":1,"segment_ids":[1],"mode":"reencode"}'
```

ジョブ成功後、出力結果を確認します。

```powershell
curl.exe "http://127.0.0.1:8000/api/v1/exports"
dir data\outputs\exports /s
dir data\thumbnails /s
dir data\previews /s
```

APIレスポンスには、保存先の相対パスとブラウザ確認用URLが含まれます。

```text
output_path / output_url
thumbnail_path / thumbnail_url
preview_path / preview_url
```

`copy` modeは高速ですが、キーフレーム都合で開始・終了位置が数秒ずれる場合があります。境界精度を優先する場合は既定の `reencode` modeを使ってください。

### 7. フィードバック

検出されたシーン区間に、モデル改善用のフィードバックを記録できます。これはシーンデータベースではなく、検出結果に対する学習改善用の履歴です。動画本体や切り出し動画はDBに保存せず、検出結果、segment、モデルバージョン、ラベル、時刻スナップショットだけを保存します。

ラベル:

```text
positive  正しい検出
negative  誤検出
ignore    学習には使わない
```

シーン区間にフィードバックを付ける例:

```powershell
Invoke-RestMethod -Method Post `
  -Uri "http://127.0.0.1:8000/api/v1/feedback" `
  -ContentType "application/json" `
  -Body '{"detection_id":3,"segment_id":1,"label":"negative","source":"manual","memo":"似ているが目的シーンではない"}'
```

フィードバック一覧:

```powershell
curl.exe "http://127.0.0.1:8000/api/v1/feedback?detection_id=3"
```

Web UIでは、シーン一覧に表示される `正しい` / `誤検出` / `無視` ボタンから登録できます。同じシーンへの再登録は新規追加ではなくラベルの更新になります。

判断用サムネイルは、シーン一覧の取得時に不足分を自動生成します。保存先は次の通りです。

```text
data\thumbnails\detections\detection_<ID>\segment_001.jpg
```

フィードバックを再学習に含めると、対象シーン区間内から複数フレームを等間隔にサンプリングしてOpenCLIP特徴量を生成し、`data\features\feedback\...` に保存します。DBにはフィードバックID、ラベル、時刻、相対パスなどのメタデータだけを保持します。

フィードバック特徴量のサンプリングは環境変数で調整できます。

```text
AISD_FEEDBACK_MAX_FRAMES_PER_SEGMENT=5
AISD_FEEDBACK_MIN_FRAME_INTERVAL_SEC=0.5
```

## ジョブ確認とキャンセル

ジョブ一覧:

```powershell
curl.exe "http://127.0.0.1:8000/api/v1/jobs"
```

ジョブ確認:

```powershell
curl.exe "http://127.0.0.1:8000/api/v1/jobs/1"
```

ジョブログ:

```powershell
curl.exe "http://127.0.0.1:8000/api/v1/jobs/1/logs"
```

失敗またはキャンセル済みジョブの再試行:

```powershell
curl.exe -X POST "http://127.0.0.1:8000/api/v1/jobs/1/retry"
```

キャンセル要求:

```powershell
curl.exe -X POST "http://127.0.0.1:8000/api/v1/jobs/1/cancel"
```

キャンセルは処理の安全な境界で反映されます（開始前のジョブは即時キャンセルされます）。Exportでffmpeg実行中の場合はプロセスを終了し、途中の出力ファイルは削除されます。サーバー再起動時に実行中・待機中だったジョブは `INTERRUPTED` として失敗扱いになり、再試行できます。

Web UIでは、`ジョブ` タブから直近ジョブ、詳細、ログを確認できます。実行中ジョブには `キャンセル` ボタン、`failed` / `cancelled` のジョブには `再試行` ボタンが表示されます。画面側のジョブ完了待ちは2時間でタイムアウトしますが、ジョブ自体は継続している場合があるため、その場合はジョブタブで状態を確認してください。

## 効率化と計測

- OpenCLIPモデルはプロセス内でキャッシュされ、ジョブごとに読み直しません。前処理のresize/crop/正規化はGPU側で行います。
- フレーム抽出は既定でffmpeg/NVDECを試し、224x224へ縮小済みのフレームだけを受け取ります。使えない場合はOpenCVへフォールバックします。`AISD_FRAME_EXTRACTOR=opencv` で固定できます。
- デコードとGPU推論はproducer-consumerで並行化されます。キャンセル確認と進捗DB更新は間引きます。
- 特徴量chunkは既定1024フレーム単位でまとめます。モデル学習は特徴量を1周だけ読み、centroidとscore統計を同時に導出します。
- 検出特徴量は動画SHA・frame interval・extractor設定でキャッシュされます。同じ動画を別モデルや別thresholdで再検出する場合はOpenCLIPを回し直しません。
- 検出では任意で二段階検出を選べます。粗い間隔で候補を探し、候補周辺だけ細かい間隔で再検出します。高速ですが、粗いサンプルの間に収まる短いシーンは取りこぼす可能性があります。
- ジョブ結果のcheckpointには `timings` として、デコード待ち・前処理・GPU・キャッシュ・ffmpegなどの所要時間が入ります。

## ストレージ確認とcleanup

容量確認:

```powershell
curl.exe "http://127.0.0.1:8000/api/v1/system/storage"
```

cleanup見積もり:

```powershell
Invoke-RestMethod -Method Post `
  -Uri "http://127.0.0.1:8000/api/v1/system/cleanup" `
  -ContentType "application/json" `
  -Body '{"dry_run":true,"targets":["temp","previews","thumbnails"],"older_than_hours":24}'
```

cleanup実行:

```powershell
Invoke-RestMethod -Method Post `
  -Uri "http://127.0.0.1:8000/api/v1/system/cleanup" `
  -ContentType "application/json" `
  -Body '{"dry_run":false,"targets":["temp","previews","thumbnails"],"older_than_hours":24}'
```

cleanup対象は再生成可能な派生物と一時ファイルに限定しています。学習動画、特徴量、モデル、Export済み動画は削除しません。

Web UIでは、`ストレージ` セクションから容量確認、cleanup見積もり、cleanup実行ができます。

## 設定UI

現在の編集可能な設定:

```powershell
curl.exe "http://127.0.0.1:8000/api/v1/settings"
```

設定更新:

```powershell
Invoke-RestMethod -Method Put `
  -Uri "http://127.0.0.1:8000/api/v1/settings" `
  -ContentType "application/json" `
  -Body '{"values":{"default_padding_sec":1.0,"default_merge_gap_sec":1.5}}'
```

Web UIでは、`設定` セクションから以下を変更できます。

- frame interval既定値
- training / detection batch size
- smoothing window
- merge gap
- padding
- min/max segment duration
- feedback sampling

設定はDBに保存され、新しい特徴量抽出、検出、シーン区間生成、feedback再学習に反映されます。

## モデルロールバック

ロールバックはファイルをコピーせず、有効なモデルバージョンを指す値だけを変更します。モデル学習中にロールバックした場合、学習完了で新しいバージョンは作成されますが、有効バージョンはロールバック先のまま保持されます。同じモデルに対する学習ジョブは同時に1つだけ開始できます。

```powershell
Invoke-RestMethod -Method Post `
  -Uri "http://127.0.0.1:8000/api/v1/models/1/rollback" `
  -ContentType "application/json" `
  -Body '{"version_id":1}'
```

## 保存先

主な保存先:

```text
data\uploads\                 アップロード動画
data\features\                OpenCLIP特徴量
data\models\                  モデル成果物
data\outputs\detections\      timeline JSON
data\outputs\exports\         切り出し動画
data\thumbnails\              サムネイル
data\previews\                軽量プレビュー
data\logs\                    ログ
data\app.db                   SQLite DB
```

DBには巨大バイナリを保存しません。動画、特徴量、モデル、出力ファイルはファイルシステムに保存し、DBにはメタデータと相対パスだけを保存します。

## APIエラー形式

APIエラーは統一形式で返します。stack traceはレスポンスに返しません。

```json
{
  "data": null,
  "error": {
    "error_code": "REQUEST_VALIDATION_ERROR",
    "message": "Request validation failed.",
    "detail": {},
    "recoverable": true,
    "suggested_action": "Check the request body, path, and query parameters.",
    "request_id": "..."
  },
  "request_id": "..."
}
```

## 現時点の制限

- thresholdのモデル別チューニングUIはまだ最小限です。
- フィードバック再学習はsegment内の少数フレームを使う初期実装です。重み付けや能動学習UIは次段階です。
- cleanupは `temp` / `previews` / `thumbnails` 対象です。モデルやExport済み動画の削除UIは未実装です。
- プレビューとサムネイルはExportジョブ成功時に生成されます。既存Exportに対する後追い生成APIは未実装です。
- Web UIはローカル開発用で、認証や複数ユーザー運用は対象外です。
- CPU fallbackは優先していません。

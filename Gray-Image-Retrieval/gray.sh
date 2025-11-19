#!/bin/bash

# 1. 出力用フォルダを作成
mkdir -p gray_output

echo "--- グレースケール一括変換を開始します ---"

# 2. ループを実行 (修正点：大文字の拡張子もパターンに追加)
for file in *.png *.jpg *.jpeg *.PNG *.JPG *.JPEG; do
  
  # 3. ファイルが実在するかをチェック
  if [ -f "$file" ]; then
    
    echo "処理中のファイル: $file"
    
    # 4. ファイル名から拡張子を除いた部分を取得
    #    (例: ILSVRC2012_val_00000355.JPEG -> ILSVRC2012_val_00000355)
    filename_noext="${file%.*}"
    output_name="gray_output/${filename_noext}_gray.png"
    
    # 5. ffmpeg を実行
    ffmpeg -loglevel error -i "$file" -vf "colorchannelmixer=.299:.587:.114:0:.299:.587:.114:0:.299:.587:.114:0" "$output_name"
    
    # 6. 直前のコマンド(ffmpeg)が成功したかチェック
    if [ $? -eq 0 ]; then
      echo "  -> 成功: $output_name"
    else
      echo "  !!! 失敗: $file の処理中にエラーが発生しました !!!"
    fi
    
  fi
  
done

echo "--- 変換処理が終了しました ---"

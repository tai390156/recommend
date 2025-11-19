mkdir -p gray_output

for f in *.JPEG; do
  ffmpeg -i "$f" -vf format=gray "gray_output/${f%.*}_gray.JPEG"
done


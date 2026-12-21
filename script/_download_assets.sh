cd assets
python _download.py

unzip background_texture.zip
rm -rf background_texture.zip

unzip embodiments.zip
rm -rf embodiments.zip

unzip objects.zip
rm -rf objects.zip

cd ..
echo "Configuring Path ..."
python ./script/update_embodiment_config_path.py

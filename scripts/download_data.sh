modelscope download --dataset chenshaohon/trade-agent-data --local_dir ./data
unzip -d ./data/qlib_data ./data/qlib_data.zip
mv data/qlib_data/qlib_data/* data/qlib_data/
rm -rf data/qlib_data/qlib_data/
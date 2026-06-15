FROM verlai/verl:vllm017.latest

RUN pip install pyqlib swanlab akshare --ignore-installed blinker --break-system-packages

WORKDIR /

RUN git clone https://github.com/volcengine/verl && cd verl && pip3 install --no-deps -e ".[vllm]" && pip install transformers==5.3.0 flash-linear-attention

CMD ["bash", "run_grpo.sh"]
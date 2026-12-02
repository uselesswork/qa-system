"""Explicitly retry due business usage records without changing request IDs."""
import argparse
import os
from dotenv import load_dotenv
from src.observability.business_usage import outbox, send_pending


def main():
    load_dotenv()
    parser = argparse.ArgumentParser()
    parser.add_argument('--limit', type=int, default=100)
    args = parser.parse_args()
    url = os.getenv('HUB_BUSINESS_USAGE_URL')
    if not url:
        parser.error('HUB_BUSINESS_USAGE_URL is required')
    sent, failed = send_pending(outbox(), url, args.limit)
    print(f'confirmed={sent} retained={failed}')


if __name__ == '__main__':
    main()

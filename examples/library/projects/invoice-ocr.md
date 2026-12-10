---
title: Serverless Invoice Data Extraction
summary: Serverless pipeline that extracts structured data from scanned invoices using OCR and a fine-tuned vision model.
tech: [Python, AWS Lambda, Amazon S3, Amazon DynamoDB, PyTorch, Tesseract, AWS CDK]
tags: [cloud, computer-vision, serverless]
start: 2025-07
end: 2025-09
---
## Architecture
Invoices uploaded to S3 trigger an AWS Lambda function that runs OCR and field extraction. Results are stored in DynamoDB and exposed through API Gateway. All infrastructure is defined as code with AWS CDK.

## Extraction model
Combined Tesseract OCR with a small PyTorch layout model fine-tuned on 600 labelled invoices to locate fields like NIP, total amount and due date. Field-level accuracy reached 93%.

## Cost and performance
Packaged the model as a Lambda container image and tuned memory settings, keeping processing under 4 seconds per page at roughly $0.002 per invoice.

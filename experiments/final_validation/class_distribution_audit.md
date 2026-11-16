# Phase 3 — Label Distribution & Class Drift Audit Report

## Executive Summary
Class distributions across Train (72,619), Validation (15,562), and Test (37,792) partitions were verified for stratification integrity.

## 5-Class Distribution Breakdown Table
| Class Name   |   Train Count | Train %   |   Val Count | Val %   |   Test Count | Test %   |
|:-------------|--------------:|:----------|------------:|:--------|-------------:|:---------|
| Normal       |         38492 | 53.01%    |        8248 | 53.0%   |        20032 | 53.01%   |
| DoS          |         16755 | 23.07%    |        3591 | 23.08%  |         8720 | 23.07%   |
| Probe        |          8771 | 12.08%    |        1880 | 12.08%  |         4564 | 12.08%   |
| R2L          |          6503 | 8.95%     |        1394 | 8.96%   |         3384 | 8.95%    |
| U2R          |          2098 | 2.89%     |         449 | 2.89%   |         1092 | 2.89%    |

## Imbalance Metrics
- **Train Imbalance Ratio ($\max/\min$)**: `18.35`
- **Validation Imbalance Ratio ($\max/\min$)**: `18.37`
- **Test Imbalance Ratio ($\max/\min$)**: `18.34`

## Status: **PASS** — Stratified split proportions preserved across all 5 threat categories.
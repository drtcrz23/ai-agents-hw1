#!/usr/bin/env python3
"""
Воспроизведение эксперимента: Размер графов вызовов Alibaba (SoCC '21, п. 3.1, Fig 3(a))

Цель: посчитать долю графов с более чем 40 уникальными микросервисами.

Данные: три архива MSCallGraph_*.tar.gz из data/
Формат CSV: ,traceid,timestamp,rpcid,um,rpctype,dm,interface,rt

Метрика: fraction_gt_40 = count(traceid с >40 уникальными узлами) / count(все валидные traceid)

PDF page 4: §3.1 "more than 10% of call graphs contain more than 40 unique microservices"
PDF page 5: Figure 3(a) CDF распределения количества микросервисов
"""

import csv
import tarfile
from collections import defaultdict
from pathlib import Path


def is_valid_id(value: str) -> bool:
    """Проверяет, является ли ID непустым и не маркером пропуска"""
    if not value:
        return False
    lower = value.lower().strip()
    if lower in ('nan', 'null', 'unknown', 'unavailable', '-'):
        return False
    return True


def process_csv_stream(csv_content: bytes) -> tuple[set, set, int]:
    """
    Обрабатывает CSV-поток потоково.
    
    Возвращает (valid_traceids_set, nodes_by_traceid_dict, invalid_rows_count)
    
    valid_traceids_set: множество уникальных traceid с хотя бы одной валидной строкой
    nodes_by_traceid_dict: словарь traceid -> set узлов (um и dm)
    invalid_rows_count: количество строк, которые не учитываются в знаменателе (пустой traceid)
    
    Использует csv.reader для корректного разбора CSV.
    """
    text = csv_content.decode('utf-8', errors='replace')
    
    # Используем csv.reader для корректного разбора
    reader = csv.reader(text.splitlines())
    
    valid_traceids = set()
    nodes_by_traceid = defaultdict(set)
    invalid_rows = 0
    
    header_checked = False
    
    for row in reader:
        if not row or all(cell.strip() == '' for cell in row):
            continue
        
        # Проверяем заголовок
        if not header_checked:
            header_checked = True
            expected_header = [',traceid,timestamp,rpcid,um,rpctype,dm,interface,rt']
            actual_header = ','.join(row)
            # Не требуем точного совпадения, просто фиксируем что заголовок есть
            continue
        
        # traceid - это второй элемент (индекс 1), так как первый элемент пустой
        if len(row) < 2:
            invalid_rows += 1
            continue
        
        traceid = row[1]
        
        # Пустой traceid - не учитываем в знаменателе
        if not traceid or traceid.strip() == '':
            invalid_rows += 1
            continue
        
        # Валидный traceid - добавляем в множество
        valid_traceids.add(traceid)
        
        # Собираем узлы (um и dm)
        nodes = set()
        
        if len(row) >= 5:
            um = row[4]
            if is_valid_id(um):
                nodes.add(um)
        
        if len(row) >= 7:
            dm = row[6]
            if is_valid_id(dm):
                nodes.add(dm)
        
        # Добавляем узлы к traceid
        nodes_by_traceid[traceid].update(nodes)
    
    return valid_traceids, nodes_by_traceid, invalid_rows


def main():
    data_dir = Path('data')
    archives = sorted(data_dir.glob('MSCallGraph_*.tar.gz'))
    
    if not archives:
        print("Error: No MSCallGraph archives found in data/")
        return
    
    # Используем один словарь traceid -> set узлов для всех архивов
    all_nodes_by_traceid = defaultdict(set)
    total_invalid_rows = 0
    
    for archive in archives:
        print(f"Processing {archive.name}...", flush=True)
        
        with tarfile.open(archive, 'r:gz') as tar:
            csv_member = None
            for member in tar.getmembers():
                if member.isfile() and (member.name.endswith('.csv') or ',' in member.name):
                    csv_member = member
                    break
            
            if csv_member is None:
                print(f"  Warning: No CSV file found in {archive.name}")
                continue
            
            with tar.extractfile(csv_member) as f:
                if f is None:
                    print(f"  Warning: Could not extract {csv_member.name}")
                    continue
                
                content = f.read()
                valid_traceids, nodes_by_traceid, invalid_count = process_csv_stream(content)
                
                # Объединяем узлы для всех traceid (включая дубликаты из других архивов)
                for traceid in valid_traceids:
                    all_nodes_by_traceid[traceid].update(nodes_by_traceid[traceid])
                
                total_invalid_rows += invalid_count
                
                print(f"  Valid traceids: {len(valid_traceids)}, Invalid rows: {invalid_count}")
    
    # Считаем метрику
    graphs_gt_40 = 0
    graphs_total = len(all_nodes_by_traceid)
    
    for traceid, nodes in all_nodes_by_traceid.items():
        if len(nodes) > 40:
            graphs_gt_40 += 1
    
    print(f"\nCOUNTS {graphs_gt_40} {graphs_total}")
    
    if graphs_total > 0:
        fraction = graphs_gt_40 / graphs_total
        print(f"METRIC fraction_gt_40 {fraction}")
    else:
        print("METRIC fraction_gt_40 0")


if __name__ == '__main__':
    main()

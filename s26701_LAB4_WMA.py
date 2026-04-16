#!/usr/bin/env python3
"""
LAB4: Optical Flow
Szablon startowy (wersja ćwiczeniowa)

Cele:
1. Wczytać plik wideo z linii komend.
2. Wyznaczyć dobre punkty do śledzenia.
3. Śledzić je metodą Lucas-Kanade.
4. Wizualizować trajektorie ruchu punktów.

Instrukcja:
- Uzupełnij wszystkie sekcje
- Najpierw uruchom detekcję punktów.
- Następnie zaimplementuj śledzenie.
- Na końcu dodaj wizualizację trajektorii.
"""

import argparse
import sys

import cv2
import numpy as np

_RED = (0, 0, 255)

def wczytaj_wideo(sciezka_wideo: str):
    """
    Otwiera plik wideo.

    - Użyj cv2.VideoCapture(...)
    - Sprawdź, czy plik został otwarty poprawnie
    - Zwróć obiekt przechwytywania wideo
    """
    cap = cv2.VideoCapture(sciezka_wideo)
    if not cap.isOpened():
        print(f"BŁĄD: Nie można otworzyć pliku: {sciezka_wideo}", file=sys.stderr)
        sys.exit(1)
    return cap



def wykryj_punkty(obraz_szary: np.ndarray):
    """
    Wykrywa punkty charakterystyczne do śledzenia.

    - Użyj cv2.goodFeaturesToTrack(...)
    - Dobierz parametry, np.:
        * maxCorners
        * qualityLevel
        * minDistance
        * blockSize
    - Zwróć wykryte punkty
    """
    feature_params = dict(maxCorners=5, qualityLevel=0.3, minDistance=7, blockSize=7)
    punkty = cv2.goodFeaturesToTrack(obraz_szary, mask=None, **feature_params)
    return punkty

def sledz_punkty(poprzedni_obraz, biezacy_obraz, poprzednie_punkty):
    """
    Śledzi punkty pomiędzy dwiema kolejnymi klatkami.

    - Użyj cv2.calcOpticalFlowPyrLK(...)
    - Zwróć:
        * nowe_punkty
        * status
        * blad
    """
    lk_params = dict(winSize=(15, 15), maxLevel=2,
                     criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 0.03))
    nowe_punkty, status, blad = cv2.calcOpticalFlowPyrLK(
        poprzedni_obraz, biezacy_obraz, poprzednie_punkty, None, **lk_params)
    return nowe_punkty, status, blad


def rysuj_punkty(obraz, punkty):
    """
    Rysuje aktualne pozycje śledzonych punktów.

    - Dla każdego punktu narysuj okrąg
    - Zwróć zmodyfikowany obraz
    """
    for p in punkty:
        x, y = p.ravel()
        cv2.circle(obraz, (int(x), int(y)), 2, _RED, -1)
    return obraz


def rysuj_trajektorie(ksztalt_obrazu, trajektorie):
    """
    Rysuje pełne trajektorie punktów od początku śledzenia.

    Parametry:
    - ksztalt_obrazu: kształt obrazu (do stworzenia pustej maski)
    - trajektorie: lista list punktów [(x,y), ...] — jedna lista na punkt
    """
    maska = np.zeros(ksztalt_obrazu, dtype=np.uint8)
    for traj in trajektorie:
        for j in range(1, len(traj)):
            cv2.line(maska, traj[j - 1], traj[j], _RED, 2)
    return maska


# ============================================================
# Główna pętla przetwarzania wideo
# ============================================================

def przetwarzaj_wideo(sciezka_wideo: str):

    cap = wczytaj_wideo(sciezka_wideo)

    # Wczytanie pierwszej klatki
    poprawnie, pierwsza_klatka = cap.read()
    if not poprawnie:
        print("BŁĄD: Nie można odczytać pierwszej klatki filmu", file=sys.stderr)
        return

    poprzedni_szary = cv2.cvtColor(pierwsza_klatka, cv2.COLOR_BGR2GRAY)

    # Wykrycie początkowych punktów (max 5)
    poprzednie_punkty = wykryj_punkty(poprzedni_szary)

    # Historia trajektorii — lista list punktów (x, y), jedna na każdy śledzony punkt
    trajektorie = [[(int(p[0][0]), int(p[0][1]))] for p in poprzednie_punkty]

    cv2.namedWindow("Optical Flow - LAB04")

    while True:
        poprawnie, klatka = cap.read()
        if not poprawnie:
            break

        biezacy_szary = cv2.cvtColor(klatka, cv2.COLOR_BGR2GRAY)

        # Śledzenie punktów
        nowe_punkty, status, blad = sledz_punkty(
            poprzedni_szary,
            biezacy_szary,
            poprzednie_punkty
        )

        aktywne_punkty = []
        nowe_trajektorie = []
        for i, (st, nowy) in enumerate(zip(status.ravel(), nowe_punkty.reshape(-1, 2))):
            if st == 1:
                x, y = int(nowy[0]), int(nowy[1])
                trajektorie[i].append((x, y))
                nowe_trajektorie.append(trajektorie[i])
                aktywne_punkty.append([[nowy[0], nowy[1]]])

        trajektorie = nowe_trajektorie

        if not aktywne_punkty:
            break

        poprzednie_punkty = np.array(aktywne_punkty, dtype=np.float32)

        # Rysowanie pełnych trajektorii od początku
        maska_trajektorii = rysuj_trajektorie(pierwsza_klatka.shape, trajektorie)

        # Rysowanie aktualnych punktów
        wynik = rysuj_punkty(klatka.copy(), poprzednie_punkty)

        # Połączenie obrazu z maską trajektorii
        wynik = cv2.add(wynik, maska_trajektorii)

        tekst = f"Sledzone punkty: {len(aktywne_punkty)}"
        cv2.putText(wynik, tekst, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 0), 2)

        cv2.imshow("Optical Flow - LAB04", wynik)

        klawisz = cv2.waitKey(30) & 0xFF
        if klawisz in (ord("q"), 27):
            break

        poprzedni_szary = biezacy_szary.copy()

    cap.release()
    cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(description="Optical Flow - LAB04, szablon startowy")
    parser.add_argument("--video", required=True, help="Ścieżka do pliku wideo")

    args = parser.parse_args()

    przetwarzaj_wideo(args.video)


if __name__ == "__main__":
    main()
from zaslon.detectors.pii import (PIIDetector, valid_iban, valid_iin, valid_inn, valid_luhn, valid_ogrn,
                                  valid_snils)
from zaslon.detectors.secrets import SecretsDetector


def kinds(text):
    return [f.kind for f in PIIDetector().scan(text)]


def test_snils_checksum():
    assert valid_snils("112-233-445 95")
    assert not valid_snils("112-233-445 96")


def test_inn_checksum():
    assert valid_inn("7707083893")        # Сбербанк
    assert not valid_inn("7707083894")
    assert valid_inn("500100732259")
    assert not valid_inn("500100732250")


def test_ogrn_checksum():
    assert valid_ogrn("1027700132195")    # Сбербанк
    assert not valid_ogrn("1027700132196")


def test_iin_checksum():
    # 12-digit number with a wrong check digit is not an ИИН
    good = next(f"8506153{n:04d}{c}" for n in range(10000) for c in range(10)
                if valid_iin(f"8506153{n:04d}{c}"))
    bad = good[:-1] + str((int(good[-1]) + 1) % 10)
    assert valid_iin(good) and not valid_iin(bad)


def test_luhn_and_iban():
    assert valid_luhn("4111 1111 1111 1111")
    assert not valid_luhn("4111 1111 1111 1112")
    assert valid_iban("KZ86125KZT5004100100")
    assert not valid_iban("KZ87125KZT5004100100")
    assert valid_iban("DE89 3704 0044 0532 0130 00")


def test_detect_in_context():
    text = ("Клиент Иванов, телефон +7 (916) 123-45-67, почта ivanov@mail.ru, "
            "карта 4111 1111 1111 1111, СНИЛС 112-233-445 95, ИНН 7707083893, паспорт 4510 123456.")
    assert kinds(text) == ["PHONE", "EMAIL", "CARD", "SNILS", "INN", "PASSPORT_RU"]


def test_no_false_positives_on_plain_numbers():
    text = "Заказ 4510123456 оформлен, трек 12345678901, сумма 150000 тенге, версия 3.11.4, год 2026."
    assert kinds(text) == []


def test_inn_needs_context():
    assert kinds("номер 7707083893") == []
    assert kinds("ИНН 7707083893") == ["INN"]


def test_secrets():
    text = ("key sk-proj-" + "a" * 20 + "B" * 20 + " and AKIAABCDEFGHIJKLMNOP, "
            "token ghp_" + "x1" * 18 + ", db postgres://admin:S3cr3t!@db.local:5432/app, password = 'Xk9#mQ2!vL'")
    got = [f.kind for f in SecretsDetector().scan(text)]
    assert got == ["OPENAI_KEY", "AWS_ACCESS_KEY", "GITHUB_TOKEN", "CONNECTION_STRING", "PASSWORD"]


def test_low_entropy_password_ignored():
    assert SecretsDetector().scan("password = aaaaaaaaaa") == []


def test_person_names():
    def people(t):
        return [f.text for f in PIIDetector().scan(t) if f.kind == "PERSON"]
    assert people("Звонила Анна Викторовна Смирнова") == ["Анна Викторовна Смирнова"]
    assert people("подписал А.В. Сидоров, проверил Петров И. И.") == ["А.В. Сидоров", "Петров И. И."]
    assert people("Асқаров Ерлан Болатұлы, программист") == ["Асқаров Ерлан Болатұлы"]
    assert people("Новый Год Наступает Скоро, Москва Сити") == []

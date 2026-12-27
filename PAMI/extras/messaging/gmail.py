"""gmail: sending of e-mails through the Gmail SMTP server.

The e-mails are sent by the class :class:`gmail`.
"""

__copyright__ = """
Copyright (C)  2021 Rage Uday Kiran

     This program is free software: you can redistribute it and/or modify
     it under the terms of the GNU Affero General Public License as published by
     the Free Software Foundation, either version 3 of the License, or
     (at your option) any later version.

     This program is distributed in the hope that it will be useful,
     but WITHOUT ANY WARRANTY; without even the implied warranty of
     MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
     GNU Affero General Public License for more details.

     You should have received a copy of the GNU Affero General Public License
     along with this program.  If not, see <https://www.gnu.org/licenses/>.
"""

import sys
import smtplib, ssl


from email.message import EmailMessage

class gmail:

    """Sending of e-mails through the Gmail SMTP server.

    Long mining runs can send their results by e-mail. Every call of :meth:`send` connects to ``smtp.gmail.com`` on port
    587, starts TLS, logs in and sends one plain-text message from the account.

    Parameters
    ----------
    userName : str
        Gmail address of the sender, also used as the ``From`` header.
    password : str
        Password of the account; Gmail requires an app password for SMTP login.

    See Also
    --------
    PAMI.extras.messaging.discord.discord : Sending of messages to a Discord channel.

    Examples
    --------
    >>> from PAMI.extras.messaging.gmail import gmail
    >>> mailer = gmail("sender@gmail.com", "app-password")
    >>> mailer.send("receiver@example.com", "PAMI results", "1024 patterns found")  # doctest: +SKIP
    """
    def __init__(self, userName: str, password: str) -> None:
        self.userName = userName
        self.password = password


    def send(self, toAddress: str, subject: str, body: str) -> None:
        """Send a plain-text e-mail.

        An error while connecting, logging in or sending is printed and not raised, and the connection is always closed.

        Parameters
        ----------
        toAddress : str
            Address of the receiver.
        subject : str
            Subject of the e-mail.
        body : str
            Text of the e-mail.

        Returns
        -------
        None
        """
        smtp_server = None
        try:
            smtp_server = smtplib.SMTP('smtp.gmail.com', 587)

            smtp_server.starttls()
            smtp_server.login(self.userName, self.password)

            message = EmailMessage()
            message.set_content(body)

            message['Subject'] = subject
            message['From'] = self.userName
            message['To'] = toAddress

            smtp_server.send_message(message)
        except Exception as e:
            # Print any error messages to stdout
            print(e)
        finally:
            if smtp_server is not None:
                try:
                    smtp_server.quit()
                except (smtplib.SMTPException, OSError):
                    smtp_server.close()
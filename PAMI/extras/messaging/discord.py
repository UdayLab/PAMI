"""discord: sending of messages to a Discord channel through a webhook.

The messages are sent by the class :class:`discord`.
"""

from discord import SyncWebhook


class discord:

    """Sending of messages to a Discord channel through a webhook.

    Long mining runs can report their progress or results to a Discord channel. A webhook URL of the channel is created
    in the channel settings (see https://support.discord.com/hc/en-us/articles/228383668-Intro-to-Webhooks), and every
    call of :meth:`send` posts one message with ``discord.SyncWebhook``.

    Parameters
    ----------
    url : str
        Webhook URL of the Discord channel.

    See Also
    --------
    PAMI.extras.messaging.gmail.gmail : Sending of e-mails through Gmail.

    Notes
    -----
    The class requires the optional package ``discord.py``.

    Examples
    --------
    >>> from PAMI.extras.messaging.discord import discord
    >>> channel = discord("https://discord.com/api/webhooks/<id>/<token>")
    >>> channel.send("Mining finished: 1024 patterns in 12.3 s")  # doctest: +SKIP
    """
    def __init__(self, url: str) -> None:
        self.url = url


    def send(self, message: str) -> None:
        """Post a message to the channel.

        An error (e.g. an invalid URL or no network) is printed and not raised.

        Parameters
        ----------
        message : str
            Text of the message.

        Returns
        -------
        None
        """
        try:
            webhook = SyncWebhook.from_url(self.url)
            webhook.send(message)
        except Exception as e:
            # Print any error messages to stdout
            print(e)